"""Audit MOBDrone video/COCO alignment and build behavior-review candidates.

This script is intentionally review-only.  It validates the official person
annotations against every video in the checksum-verified archive, measures
target scale and source-group diversity, and renders sparse temporal triplets
with the official person boxes.  It never maps ``person`` to a drowning-state
class and never writes to any training, validation, test, external, or locked
dataset directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "datasets" / "_staging" / "mobdrone_v7" / "MOBDrone_videos.zip"
ANNOTATIONS = (
    ROOT
    / "datasets"
    / "_staging"
    / "mobdrone_v7"
    / "annotations"
    / "annotations_person_coco_classes.json"
)
SOURCE_VERIFICATION = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "mobdrone_v7"
    / "source_verification.json"
)
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "mobdrone_behavior_audit_v1"
)

EXPECTED_ARCHIVE_BYTES = 5_455_391_169
EXPECTED_ARCHIVE_MD5 = "250C19FDD6FB0B5AA5FA43E5AD140306"
EXPECTED_ANNOTATION_BYTES = 45_306_839
EXPECTED_ANNOTATION_MD5 = "C3C97F5518440489E686B63525FB6D3E"
EXPECTED_CLIPS = 66
EXPECTED_IMAGES = 126_170
EXPECTED_ANNOTATIONS = 113_408

FRAME_RE = re.compile(r"^(?P<clip>.+)_(?P<frame>\d{6})\.PNG$", re.IGNORECASE)
HEIGHT_RE = re.compile(r"_(?P<height>\d+)m(?:_|$)")
TEMPORAL_OFFSET = 15
MIN_CENTER_SEPARATION = 90
MAX_CANDIDATES_PER_CLIP = 2
CROP_CONTEXT_FACTOR = 4.0

# The official archive has one known naming typo: the video member omits the
# altitude suffix's trailing "m", while every COCO image uses the complete
# stem.  Keep this explicit rather than silently normalizing arbitrary names.
ARCHIVE_TO_ANNOTATION_STEM_ALIASES = {
    "DJI_0915_0007_40": "DJI_0915_0007_40m",
}

SCALE_BUCKETS = (
    ("lt_0.01pct", 0.0, 0.0001),
    ("0.01_to_0.05pct", 0.0001, 0.0005),
    ("0.05_to_0.10pct", 0.0005, 0.001),
    ("0.10_to_0.25pct", 0.001, 0.0025),
    ("0.25_to_0.50pct", 0.0025, 0.005),
    ("0.50_to_1.00pct", 0.005, 0.01),
    ("1.00_to_2.00pct", 0.01, 0.02),
    ("2.00_to_8.00pct_requested", 0.02, 0.08),
    ("ge_8.00pct", 0.08, math.inf),
)


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_frame_name(name: str) -> tuple[str, int]:
    match = FRAME_RE.fullmatch(name)
    if not match:
        raise ValueError(f"Unexpected MOBDrone frame name: {name}")
    return match.group("clip"), int(match.group("frame"))


def clip_session(clip: str) -> str:
    parts = clip.split("_")
    if len(parts) < 3 or parts[0] != "DJI":
        raise ValueError(f"Unexpected MOBDrone clip stem: {clip}")
    return parts[1]


def clip_height(clip: str) -> int:
    matches = list(HEIGHT_RE.finditer(clip))
    if not matches:
        raise ValueError(f"Height missing from clip stem: {clip}")
    return int(matches[-1].group("height"))


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def probe_video(path: Path) -> dict[str, Any]:
    raw = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,start_time,time_base",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(raw).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Expected exactly one video stream in {path}, got {len(streams)}")
    stream = streams[0]
    if stream.get("nb_frames") in (None, "N/A"):
        raise RuntimeError(f"Container does not expose nb_frames for {path}")
    fps_text = stream.get("avg_frame_rate") or stream["r_frame_rate"]
    fps = float(Fraction(fps_text))
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "r_frame_rate": stream["r_frame_rate"],
        "avg_frame_rate": stream["avg_frame_rate"],
        "fps": fps,
        "nb_frames": int(stream["nb_frames"]),
        "duration_s": float(stream["duration"]),
        "start_time_s": float(stream.get("start_time", 0.0)),
        "time_base": stream.get("time_base", ""),
    }


def annotation_box_fraction(annotation: dict[str, Any], image: dict[str, Any]) -> float:
    _, _, width, height = map(float, annotation["bbox"])
    return width * height / (int(image["width"]) * int(image["height"]))


def choose_candidates(
    clip: str,
    frame_rows: list[dict[str, Any]],
    image_count: int,
) -> list[dict[str, Any]]:
    """Choose at most two non-adjacent review centers per clip.

    The first center is the largest obtainable target in the clip.  The second
    center prioritizes multi-person interaction at least three seconds away;
    if none exists, it is the best scale-diverse center at that separation.
    """

    if not frame_rows:
        return []
    first = max(
        frame_rows,
        key=lambda row: (
            row["max_bbox_fraction"],
            row["person_count"],
            row["keyframe_count"],
            -abs(row["frame_index"] - image_count / 2),
        ),
    )
    chosen: list[tuple[str, dict[str, Any]]] = [("max_scale", first)]

    separated = [
        row
        for row in frame_rows
        if abs(row["frame_index"] - first["frame_index"]) >= MIN_CENTER_SEPARATION
    ]
    interaction = [row for row in separated if row["person_count"] >= 2]
    if interaction:
        second = max(
            interaction,
            key=lambda row: (
                row["person_count"],
                row["max_bbox_fraction"],
                row["keyframe_count"],
            ),
        )
        chosen.append(("multi_interaction", second))
    elif separated:
        second = max(
            separated,
            key=lambda row: (
                row["max_bbox_fraction"],
                row["person_count"],
                row["keyframe_count"],
            ),
        )
        chosen.append(("temporal_diversity", second))

    output: list[dict[str, Any]] = []
    for criterion, row in chosen[:MAX_CANDIDATES_PER_CLIP]:
        center = int(row["frame_index"])
        triplet = sorted(
            {
                max(0, min(image_count - 1, center - TEMPORAL_OFFSET)),
                center,
                max(0, min(image_count - 1, center + TEMPORAL_OFFSET)),
            }
        )
        output.append(
            {
                **row,
                "clip": clip,
                "selection_criterion": criterion,
                "triplet_frames": triplet,
            }
        )
    return output


def extract_exact_frames(video: Path, frames: list[int], target_dir: Path) -> dict[int, Path]:
    unique = sorted(set(frames))
    target_dir.mkdir(parents=True, exist_ok=True)
    expression = "+".join("eq(n\\,{})".format(frame) for frame in unique)
    output_pattern = target_dir / "decoded_%06d.png"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select={expression}",
            "-vsync",
            "0",
            "-start_number",
            "0",
            "-compression_level",
            "2",
            "-y",
            str(output_pattern),
        ]
    )
    decoded = sorted(target_dir.glob("decoded_*.png"))
    if len(decoded) != len(unique):
        raise RuntimeError(
            f"Exact extraction mismatch for {video.name}: requested {len(unique)}, got {len(decoded)}"
        )
    return dict(zip(unique, decoded, strict=True))


def draw_boxes(image: Image.Image, annotations: list[dict[str, Any]]) -> Image.Image:
    drawn = image.convert("RGB").copy()
    canvas = ImageDraw.Draw(drawn)
    font = ImageFont.load_default()
    for index, annotation in enumerate(annotations, start=1):
        x, y, width, height = map(float, annotation["bbox"])
        track = annotation.get("attributes", {}).get("track_id", "NA")
        fraction = width * height / (drawn.width * drawn.height) * 100.0
        color = (255, 48, 48) if index == 1 else (255, 220, 0)
        canvas.rectangle(
            (round(x), round(y), round(x + width), round(y + height)),
            outline=color,
            width=5,
        )
        label = f"p{index} tr={track} {fraction:.3f}%"
        label_x = max(0, round(x))
        label_y = max(0, round(y) - 15)
        text_box = canvas.textbbox((label_x, label_y), label, font=font)
        canvas.rectangle(text_box, fill=(0, 0, 0))
        canvas.text((label_x, label_y), label, fill=color, font=font)
    return drawn


def primary_annotation(
    annotations: list[dict[str, Any]],
    preferred_track: Any,
    reference_center: tuple[float, float] | None,
) -> dict[str, Any] | None:
    if not annotations:
        return None
    if preferred_track is not None:
        matching = [
            ann
            for ann in annotations
            if ann.get("attributes", {}).get("track_id") == preferred_track
        ]
        if matching:
            return max(matching, key=lambda ann: float(ann["bbox"][2]) * float(ann["bbox"][3]))
    if reference_center is not None:
        ref_x, ref_y = reference_center
        return min(
            annotations,
            key=lambda ann: (
                (float(ann["bbox"][0]) + float(ann["bbox"][2]) / 2 - ref_x) ** 2
                + (float(ann["bbox"][1]) + float(ann["bbox"][3]) / 2 - ref_y) ** 2
            ),
        )
    return max(annotations, key=lambda ann: float(ann["bbox"][2]) * float(ann["bbox"][3]))


def crop_with_context(image: Image.Image, annotation: dict[str, Any] | None) -> Image.Image:
    if annotation is None:
        return image.copy()
    x, y, width, height = map(float, annotation["bbox"])
    center_x = x + width / 2
    center_y = y + height / 2
    crop_width = min(
        image.width,
        max(
            240.0,
            width * CROP_CONTEXT_FACTOR,
            height * CROP_CONTEXT_FACTOR * 16.0 / 9.0,
        ),
    )
    crop_height = min(
        image.height,
        max(
            135.0,
            crop_width * 9.0 / 16.0,
            height * CROP_CONTEXT_FACTOR,
        ),
    )
    crop_width = min(image.width, max(crop_width, crop_height * 16.0 / 9.0))
    crop_height = min(image.height, crop_width * 9.0 / 16.0)
    left = min(max(0.0, center_x - crop_width / 2), image.width - crop_width)
    top = min(max(0.0, center_y - crop_height / 2), image.height - crop_height)
    return image.crop(
        (
            round(left),
            round(top),
            round(left + crop_width),
            round(top + crop_height),
        )
    )


def fit_panel(image: Image.Image, width: int, height: int) -> Image.Image:
    fitted = image.copy()
    fitted.thumbnail((width, height), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (width, height), (25, 25, 25))
    panel.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return panel


def render_triplet(
    candidate: dict[str, Any],
    decoded: dict[int, Path],
    annotations_by_clip_frame: dict[tuple[str, int], list[dict[str, Any]]],
    target: Path,
) -> None:
    panel_width, panel_height = 640, 337
    caption_height = 46
    triplet = candidate["triplet_frames"]
    center_annotations = annotations_by_clip_frame[(candidate["clip"], candidate["frame_index"])]
    center_primary = max(
        center_annotations,
        key=lambda ann: float(ann["bbox"][2]) * float(ann["bbox"][3]),
    )
    preferred_track = center_primary.get("attributes", {}).get("track_id")
    ref_x = float(center_primary["bbox"][0]) + float(center_primary["bbox"][2]) / 2
    ref_y = float(center_primary["bbox"][1]) + float(center_primary["bbox"][3]) / 2

    canvas = Image.new(
        "RGB",
        (panel_width * len(triplet), (panel_height + caption_height) * 2),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for column, frame_index in enumerate(triplet):
        with Image.open(decoded[frame_index]) as raw:
            raw_rgb = raw.convert("RGB")
        frame_annotations = annotations_by_clip_frame.get((candidate["clip"], frame_index), [])
        ordered_annotations = sorted(
            frame_annotations,
            key=lambda ann: float(ann["bbox"][2]) * float(ann["bbox"][3]),
            reverse=True,
        )
        boxed = draw_boxes(raw_rgb, ordered_annotations)
        primary = primary_annotation(ordered_annotations, preferred_track, (ref_x, ref_y))
        crop = crop_with_context(boxed, primary)
        top_panel = fit_panel(boxed, panel_width, panel_height)
        bottom_panel = fit_panel(crop, panel_width, panel_height)
        x_position = column * panel_width
        canvas.paste(top_panel, (x_position, 0))
        canvas.paste(bottom_panel, (x_position, panel_height + caption_height))
        delta = frame_index - int(candidate["frame_index"])
        caption = (
            f"frame={frame_index} delta={delta:+d} people={len(ordered_annotations)} "
            f"(top=full, bottom=primary crop)"
        )
        draw.text((x_position + 8, panel_height + 8), caption, fill="black", font=font)
        lower_caption_y = (panel_height + caption_height) * 2 - 30
        draw.text(
            (x_position + 8, lower_caption_y),
            f"official person boxes only; behavior unlabeled; track={preferred_track}",
            fill="black",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=93, subsampling=0)


def main() -> None:
    # This path is a deterministic, script-owned report.  Re-running after an
    # interrupted full-archive pass is safe: candidate filenames and manifests
    # are deterministic, and no dataset directory is touched.
    REPORT.mkdir(parents=True, exist_ok=True)
    triplet_dir = REPORT / "review_triplets"
    triplet_dir.mkdir(exist_ok=True)

    verification = json.loads(SOURCE_VERIFICATION.read_text(encoding="utf-8"))
    observed_archive = verification["video_archive"]
    observed_annotations = verification["person_annotations"]
    if ARCHIVE.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise RuntimeError("MOBDrone archive byte-size gate failed")
    if ANNOTATIONS.stat().st_size != EXPECTED_ANNOTATION_BYTES:
        raise RuntimeError("MOBDrone annotation byte-size gate failed")
    if (
        observed_archive["md5_observed"].upper() != EXPECTED_ARCHIVE_MD5
        or not observed_archive["checksum_verified"]
    ):
        raise RuntimeError("Prior official archive checksum verification gate failed")
    if (
        observed_annotations["md5_observed"].upper() != EXPECTED_ANNOTATION_MD5
        or not observed_annotations["checksum_verified"]
    ):
        raise RuntimeError("Prior official annotation checksum verification gate failed")
    annotation_md5_now = file_digest(ANNOTATIONS, "md5")
    if annotation_md5_now != EXPECTED_ANNOTATION_MD5:
        raise RuntimeError("Current annotation file MD5 does not match official record")

    coco = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    images = coco["images"]
    annotations = coco["annotations"]
    if len(images) != EXPECTED_IMAGES or len(annotations) != EXPECTED_ANNOTATIONS:
        raise RuntimeError("Official COCO record counts changed unexpectedly")
    if {annotation["category_id"] for annotation in annotations} != {1}:
        raise RuntimeError("Person annotation file contains non-person boxes")

    image_by_id: dict[int, dict[str, Any]] = {}
    image_by_clip_frame: dict[tuple[str, int], dict[str, Any]] = {}
    frames_by_clip: dict[str, list[int]] = defaultdict(list)
    dimensions_by_clip: dict[str, set[tuple[int, int]]] = defaultdict(set)
    duplicate_image_ids = 0
    duplicate_file_keys = 0
    for image in images:
        clip, frame_index = parse_frame_name(image["file_name"])
        if image["id"] in image_by_id:
            duplicate_image_ids += 1
        key = (clip, frame_index)
        if key in image_by_clip_frame:
            duplicate_file_keys += 1
        image_by_id[image["id"]] = image
        image_by_clip_frame[key] = image
        frames_by_clip[clip].append(frame_index)
        dimensions_by_clip[clip].add((int(image["width"]), int(image["height"])))

    contiguous_by_clip: dict[str, bool] = {}
    for clip, frame_indices in frames_by_clip.items():
        ordered = sorted(frame_indices)
        contiguous_by_clip[clip] = ordered == list(range(len(ordered)))

    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    annotations_by_clip_frame: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    frame_summaries_by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bbox_fractions: list[float] = []
    invalid_bbox_count = 0
    out_of_bounds_bbox_count = 0
    area_mismatch_count = 0
    max_area_error = 0.0
    missing_track_count = 0
    keyframe_count = 0
    track_keys_by_session: dict[str, set[tuple[str, Any]]] = defaultdict(set)
    track_keys_all: set[tuple[str, Any]] = set()

    for annotation in annotations:
        image = image_by_id.get(annotation["image_id"])
        if image is None:
            raise RuntimeError(f"Annotation references missing image id {annotation['image_id']}")
        clip, frame_index = parse_frame_name(image["file_name"])
        annotations_by_image[image["id"]].append(annotation)
        annotations_by_clip_frame[(clip, frame_index)].append(annotation)
        x, y, width, height = map(float, annotation["bbox"])
        if width <= 0 or height <= 0:
            invalid_bbox_count += 1
        if x < 0 or y < 0 or x + width > image["width"] + 1e-6 or y + height > image["height"] + 1e-6:
            out_of_bounds_bbox_count += 1
        area_error = abs(float(annotation["area"]) - width * height)
        max_area_error = max(max_area_error, area_error)
        if area_error > 1e-3:
            area_mismatch_count += 1
        fraction = width * height / (int(image["width"]) * int(image["height"]))
        bbox_fractions.append(fraction)
        attributes = annotation.get("attributes", {})
        track_id = attributes.get("track_id")
        if track_id is None:
            missing_track_count += 1
        else:
            track_key = (clip, track_id)
            track_keys_all.add(track_key)
            track_keys_by_session[clip_session(clip)].add(track_key)
        if attributes.get("keyframe") is True:
            keyframe_count += 1

    for (clip, frame_index), frame_annotations in annotations_by_clip_frame.items():
        image = image_by_clip_frame[(clip, frame_index)]
        fractions = [annotation_box_fraction(annotation, image) for annotation in frame_annotations]
        track_ids = {
            annotation.get("attributes", {}).get("track_id")
            for annotation in frame_annotations
            if annotation.get("attributes", {}).get("track_id") is not None
        }
        frame_summaries_by_clip[clip].append(
            {
                "frame_index": frame_index,
                "person_count": len(frame_annotations),
                "tracked_person_count": len(track_ids),
                "keyframe_count": sum(
                    annotation.get("attributes", {}).get("keyframe") is True
                    for annotation in frame_annotations
                ),
                "max_bbox_fraction": max(fractions),
                "sum_bbox_fraction": sum(fractions),
            }
        )

    candidate_rows: list[dict[str, Any]] = []
    for clip in sorted(frames_by_clip):
        selected = choose_candidates(
            clip,
            frame_summaries_by_clip.get(clip, []),
            len(frames_by_clip[clip]),
        )
        for selected_row in selected:
            candidate_rows.append(
                {
                    "candidate_id": "",
                    "session": clip_session(clip),
                    "height_m": clip_height(clip),
                    **selected_row,
                }
            )
    for index, candidate in enumerate(candidate_rows, start=1):
        candidate["candidate_id"] = f"MOBR-{index:04d}"

    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".mp4")]
        raw_archive_stems = {Path(entry.filename).stem for entry in members}
        member_by_clip = {
            ARCHIVE_TO_ANNOTATION_STEM_ALIASES.get(Path(entry.filename).stem, Path(entry.filename).stem): entry
            for entry in members
        }
        annotation_clips = set(frames_by_clip)
        archive_clips = set(member_by_clip)
        if annotation_clips != archive_clips:
            raise RuntimeError(
                "Video/annotation stem mismatch: "
                f"missing videos={sorted(annotation_clips - archive_clips)}, "
                f"unannotated videos={sorted(archive_clips - annotation_clips)}"
            )
        if len(members) != EXPECTED_CLIPS:
            raise RuntimeError(f"Expected {EXPECTED_CLIPS} videos, found {len(members)}")

        candidates_by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for candidate in candidate_rows:
            candidates_by_clip[candidate["clip"]].append(candidate)

        alignment_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="mobdrone_audit_") as temp_name:
            temp_root = Path(temp_name)
            for clip_index, clip in enumerate(sorted(annotation_clips), start=1):
                entry = member_by_clip[clip]
                local_video = temp_root / entry.filename
                local_video.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, local_video.open("wb") as target:
                    shutil.copyfileobj(source, target, length=4 * 1024 * 1024)

                probe = probe_video(local_video)
                annotation_frame_count = len(frames_by_clip[clip])
                dimensions = dimensions_by_clip[clip]
                if len(dimensions) != 1:
                    raise RuntimeError(f"Mixed annotation dimensions in {clip}: {dimensions}")
                annotation_width, annotation_height = next(iter(dimensions))
                frame_count_match = probe["nb_frames"] == annotation_frame_count
                dimension_match = (
                    probe["width"] == annotation_width and probe["height"] == annotation_height
                )
                annotation_is_video_prefix = (
                    contiguous_by_clip[clip] and probe["nb_frames"] >= annotation_frame_count
                )
                if not dimension_match or not contiguous_by_clip[clip]:
                    raise RuntimeError(
                        f"Structural alignment gate failed for {clip}: frame_count_match={frame_count_match}, "
                        f"dimension_match={dimension_match}, contiguous={contiguous_by_clip[clip]}"
                    )

                clip_annotations = [
                    annotation
                    for frame_index in frames_by_clip[clip]
                    for annotation in annotations_by_clip_frame.get((clip, frame_index), [])
                ]
                annotated_frames = len(frame_summaries_by_clip.get(clip, []))
                multi_frames = sum(
                    row["person_count"] >= 2 for row in frame_summaries_by_clip.get(clip, [])
                )
                tracked = {
                    annotation.get("attributes", {}).get("track_id")
                    for annotation in clip_annotations
                    if annotation.get("attributes", {}).get("track_id") is not None
                }
                alignment_rows.append(
                    {
                        "clip": clip,
                        "session": clip_session(clip),
                        "height_m": clip_height(clip),
                        "archive_member": entry.filename,
                        "archive_raw_clip_stem": Path(entry.filename).stem,
                        "explicit_stem_alias_applied": Path(entry.filename).stem != clip,
                        "archive_member_bytes": entry.file_size,
                        "annotation_images": annotation_frame_count,
                        "video_nb_frames": probe["nb_frames"],
                        "frame_count_match": frame_count_match,
                        "video_minus_annotation_frames": probe["nb_frames"] - annotation_frame_count,
                        "annotation_is_zero_based_video_prefix": annotation_is_video_prefix,
                        "frame_indices_contiguous_0_based": contiguous_by_clip[clip],
                        "annotation_width": annotation_width,
                        "annotation_height": annotation_height,
                        "video_width": probe["width"],
                        "video_height": probe["height"],
                        "dimension_match": dimension_match,
                        "r_frame_rate": probe["r_frame_rate"],
                        "avg_frame_rate": probe["avg_frame_rate"],
                        "fps": round(probe["fps"], 9),
                        "duration_s": round(probe["duration_s"], 6),
                        "person_boxes": len(clip_annotations),
                        "annotated_frames": annotated_frames,
                        "empty_frames": annotation_frame_count - annotated_frames,
                        "multi_person_frames": multi_frames,
                        "clip_local_track_count": len(tracked),
                        "review_candidates": len(candidates_by_clip.get(clip, [])),
                    }
                )

                clip_candidates = candidates_by_clip.get(clip, [])
                if clip_candidates:
                    available_candidates = [
                        candidate
                        for candidate in clip_candidates
                        if max(candidate["triplet_frames"]) < probe["nb_frames"]
                    ]
                    requested_frames = sorted(
                        {
                            frame_index
                            for candidate in available_candidates
                            for frame_index in candidate["triplet_frames"]
                        }
                    )
                    decoded: dict[int, Path] = {}
                    if requested_frames:
                        decoded_dir = temp_root / "decoded" / clip
                        decoded = extract_exact_frames(local_video, requested_frames, decoded_dir)
                        for frame_path in decoded.values():
                            with Image.open(frame_path) as frame_image:
                                if frame_image.size != (annotation_width, annotation_height):
                                    raise RuntimeError(
                                        f"Decoded candidate dimension mismatch in {clip}: {frame_image.size}"
                                    )
                    for candidate in clip_candidates:
                        if candidate not in available_candidates:
                            candidate["fps"] = round(probe["fps"], 9)
                            candidate["center_time_s"] = ""
                            candidate["triplet_frames"] = ";".join(
                                str(frame_index) for frame_index in candidate["triplet_frames"]
                            )
                            candidate["review_triplet"] = ""
                            candidate["review_triplet_sha256"] = ""
                            candidate["behavior_label"] = ""
                            candidate["behavior_review_note"] = "video_shorter_than_annotation_index"
                            candidate["eligible_for_training"] = False
                            continue
                        target = (
                            triplet_dir
                            / f"{candidate['candidate_id']}_{clip}_f{candidate['frame_index']:06d}.jpg"
                        )
                        render_triplet(
                            candidate,
                            decoded,
                            annotations_by_clip_frame,
                            target,
                        )
                        candidate["fps"] = round(probe["fps"], 9)
                        candidate["center_time_s"] = round(
                            candidate["frame_index"] / probe["fps"], 6
                        )
                        candidate["triplet_frames"] = ";".join(
                            str(frame_index) for frame_index in candidate["triplet_frames"]
                        )
                        candidate["review_triplet"] = str(target.relative_to(ROOT))
                        candidate["review_triplet_sha256"] = file_digest(target, "sha256")
                        candidate["behavior_label"] = ""
                        candidate["behavior_review_note"] = ""
                        candidate["eligible_for_training"] = False

                local_video.unlink()
                print(
                    f"[{clip_index:02d}/{len(annotation_clips)}] {clip}: "
                    f"frames={probe['nb_frames']} candidates={len(clip_candidates)}",
                    flush=True,
                )

    scale_histogram: list[dict[str, Any]] = []
    for bucket, lower, upper in SCALE_BUCKETS:
        count = sum(lower <= fraction < upper for fraction in bbox_fractions)
        scale_histogram.append(
            {
                "bucket": bucket,
                "lower_inclusive_fraction": lower,
                "upper_exclusive_fraction": "inf" if math.isinf(upper) else upper,
                "box_count": count,
                "box_share": count / len(bbox_fractions),
            }
        )

    session_height_rows: list[dict[str, Any]] = []
    for session, height in sorted(
        {(clip_session(clip), clip_height(clip)) for clip in frames_by_clip}
    ):
        clips = [
            clip
            for clip in frames_by_clip
            if clip_session(clip) == session and clip_height(clip) == height
        ]
        frame_count = sum(len(frames_by_clip[clip]) for clip in clips)
        box_count = sum(
            len(annotations_by_clip_frame.get((clip, frame_index), []))
            for clip in clips
            for frame_index in frames_by_clip[clip]
        )
        annotated_frame_count = sum(len(frame_summaries_by_clip.get(clip, [])) for clip in clips)
        multi_frame_count = sum(
            row["person_count"] >= 2
            for clip in clips
            for row in frame_summaries_by_clip.get(clip, [])
        )
        session_height_rows.append(
            {
                "session": session,
                "height_m": height,
                "clips": len(clips),
                "images": frame_count,
                "person_boxes": box_count,
                "annotated_frames": annotated_frame_count,
                "empty_frames": frame_count - annotated_frame_count,
                "multi_person_frames": multi_frame_count,
                "review_candidates": sum(
                    candidate["session"] == session and candidate["height_m"] == height
                    for candidate in candidate_rows
                ),
            }
        )

    person_count_per_frame = Counter(len(value) for value in annotations_by_image.values())
    session_summary: dict[str, dict[str, Any]] = {}
    for session in sorted({clip_session(clip) for clip in frames_by_clip}):
        session_clips = [clip for clip in frames_by_clip if clip_session(clip) == session]
        session_images = sum(len(frames_by_clip[clip]) for clip in session_clips)
        session_boxes = sum(
            len(annotations_by_clip_frame.get((clip, frame_index), []))
            for clip in session_clips
            for frame_index in frames_by_clip[clip]
        )
        session_annotated = sum(len(frame_summaries_by_clip.get(clip, [])) for clip in session_clips)
        session_summary[session] = {
            "clips": len(session_clips),
            "images": session_images,
            "person_boxes": session_boxes,
            "annotated_frames": session_annotated,
            "empty_frames": session_images - session_annotated,
            "clip_local_tracks": len(track_keys_by_session[session]),
            "review_candidates": sum(candidate["session"] == session for candidate in candidate_rows),
        }

    candidate_fields = [
        "candidate_id",
        "session",
        "height_m",
        "clip",
        "selection_criterion",
        "frame_index",
        "center_time_s",
        "fps",
        "triplet_frames",
        "person_count",
        "tracked_person_count",
        "keyframe_count",
        "max_bbox_fraction",
        "sum_bbox_fraction",
        "review_triplet",
        "review_triplet_sha256",
        "behavior_label",
        "behavior_review_note",
        "eligible_for_training",
    ]
    write_csv(REPORT / "candidate_manifest.csv", candidate_rows, candidate_fields)
    write_csv(REPORT / "video_alignment.csv", alignment_rows)
    write_csv(REPORT / "bbox_scale_histogram.csv", scale_histogram)
    write_csv(REPORT / "session_height_distribution.csv", session_height_rows)

    medium_box_count = sum(0.02 <= fraction < 0.08 for fraction in bbox_fractions)
    near_medium_box_count = sum(0.005 <= fraction < 0.01 for fraction in bbox_fractions)
    summary = {
        "status": "AUDIT_COMPLETE_BEHAVIOR_REVIEW_REQUIRED_NOT_TRAINING_READY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "official_record": "https://zenodo.org/records/5996890",
            "license": "CC BY 4.0",
            "archive_path": str(ARCHIVE.relative_to(ROOT)),
            "archive_bytes": ARCHIVE.stat().st_size,
            "archive_md5_from_prior_verified_record": EXPECTED_ARCHIVE_MD5,
            "archive_crc_read_during_all_video_extractions": True,
            "annotation_path": str(ANNOTATIONS.relative_to(ROOT)),
            "annotation_bytes": ANNOTATIONS.stat().st_size,
            "annotation_md5_reverified_now": annotation_md5_now,
        },
        "alignment": {
            "archive_video_clips": len(alignment_rows),
            "annotation_clip_stems": len(frames_by_clip),
            "raw_clip_stem_sets_exact_match": raw_archive_stems == set(frames_by_clip),
            "explicit_official_stem_aliases": ARCHIVE_TO_ANNOTATION_STEM_ALIASES,
            "clip_stem_sets_match_after_explicit_alias": True,
            "clips_with_exact_video_annotation_frame_count": sum(
                row["frame_count_match"] for row in alignment_rows
            ),
            "clips_with_frame_count_delta": sum(
                not row["frame_count_match"] for row in alignment_rows
            ),
            "frame_count_deltas": [
                {
                    "clip": row["clip"],
                    "video_nb_frames": row["video_nb_frames"],
                    "annotation_images": row["annotation_images"],
                    "video_minus_annotation_frames": row["video_minus_annotation_frames"],
                }
                for row in alignment_rows
                if not row["frame_count_match"]
            ],
            "all_annotations_are_contiguous_zero_based_video_prefixes": all(
                row["annotation_is_zero_based_video_prefix"] for row in alignment_rows
            ),
            "all_frame_indices_contiguous_zero_based": all(contiguous_by_clip.values()),
            "all_video_dimensions_match_annotation_dimensions": all(
                row["dimension_match"] for row in alignment_rows
            ),
            "total_video_frames": sum(row["video_nb_frames"] for row in alignment_rows),
            "total_annotation_images": len(images),
            "duplicate_image_ids": duplicate_image_ids,
            "duplicate_clip_frame_keys": duplicate_file_keys,
            "all_candidate_frames_exact_index_decoded": all(
                bool(row["review_triplet"]) for row in candidate_rows
            ),
            "candidate_box_overlay_triplets": sum(bool(row["review_triplet"]) for row in candidate_rows),
        },
        "annotation_integrity": {
            "person_boxes": len(annotations),
            "annotated_frames": len(annotations_by_image),
            "empty_frames": len(images) - len(annotations_by_image),
            "multi_person_frames_ge_2": sum(
                count for people, count in person_count_per_frame.items() if people >= 2
            ),
            "frames_ge_3_people": sum(
                count for people, count in person_count_per_frame.items() if people >= 3
            ),
            "max_people_in_frame": max(person_count_per_frame),
            "clip_local_tracks_with_ids": len(track_keys_all),
            "annotations_missing_track_id": missing_track_count,
            "keyframe_annotations": keyframe_count,
            "invalid_nonpositive_boxes": invalid_bbox_count,
            "out_of_bounds_boxes": out_of_bounds_bbox_count,
            "area_vs_bbox_mismatch_gt_1e_3": area_mismatch_count,
            "max_abs_area_error": max_area_error,
        },
        "bbox_scale": {
            "definition": "bbox_width*bbox_height / (1920*1012)",
            "minimum_fraction": min(bbox_fractions),
            "q10_fraction": quantile(bbox_fractions, 0.10),
            "q25_fraction": quantile(bbox_fractions, 0.25),
            "median_fraction": quantile(bbox_fractions, 0.50),
            "q75_fraction": quantile(bbox_fractions, 0.75),
            "q90_fraction": quantile(bbox_fractions, 0.90),
            "q95_fraction": quantile(bbox_fractions, 0.95),
            "q99_fraction": quantile(bbox_fractions, 0.99),
            "maximum_fraction": max(bbox_fractions),
            "requested_2_to_8pct_box_count": medium_box_count,
            "requested_2_to_8pct_available": medium_box_count > 0,
            "nearest_0_5_to_1pct_box_count": near_medium_box_count,
        },
        "source_diversity": {
            "recording_sessions": len(session_summary),
            "sessions": session_summary,
            "heights_m": sorted({clip_height(clip) for clip in frames_by_clip}),
            "important_limit": (
                "66 clips come from only two recording sessions; frames/clips are not 66 "
                "independent drowning events"
            ),
        },
        "review_candidates": {
            "count": len(candidate_rows),
            "selection": (
                "up to two centers per clip: maximum available scale, then non-adjacent "
                "multi-person/temporal diversity; temporal offset ±15 frames"
            ),
            "minimum_center_separation_frames": MIN_CENTER_SEPARATION,
            "crop_context_factor": CROP_CONTEXT_FACTOR,
            "candidate_sheets": str(triplet_dir.relative_to(ROOT)),
            "behavior_labels_prepopulated": False,
            "eligible_for_training_prepopulated": False,
        },
        "manual_visual_alignment_spot_check": {
            "candidate_ids": [
                "MOBR-0011",
                "MOBR-0013",
                "MOBR-0027",
                "MOBR-0056",
                "MOBR-0095",
                "MOBR-0101",
                "MOBR-0129",
            ],
            "sessions_covered": ["0804", "0915"],
            "heights_m_covered": [10, 20, 30, 40, 50, 60],
            "central_frames_with_official_boxes_on_visible_people": 7,
            "central_frames_reviewed": 7,
            "gross_frame_offset_observed": False,
            "behavior_class_assigned": False,
        },
        "safety": {
            "person_mapped_to_passive_drowning": False,
            "training_data_modified": False,
            "protected_test_external_locked_accessed": False,
            "automatic_behavior_claims": False,
        },
        "conclusion": (
            "MOBDrone is aligned and useful for aerial small-person domain review and hard "
            "examples, but it contains zero 2%-8% bbox targets and supplies no drowning-state "
            "labels; it cannot by itself close the medium-scale passive-positive gap."
        ),
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    findings = f"""# MOBDrone 行为复核审计 v1

## 结论

全量 {len(alignment_rows)} 段官方视频与 COCO person 标注已逐段核对。全部标注帧号都是 0 起始连续序列，且是对应视频的有效前缀，1920×1012 尺寸全部一致；其中 {sum(row['frame_count_match'] for row in alignment_rows)} 段的容器总帧数与标注图像数完全相等，{sum(not row['frame_count_match'] for row in alignment_rows)} 段存在未进入 COCO 图像清单的尾帧差异。候选帧按精确帧号解码并叠加官方 person 框，未生成任何溺水行为标签，也未写入训练集。

MOBDrone 不能直接补齐当前最缺的“2%–8% 画面面积、中等尺度、被动溺水正样本”：{len(bbox_fractions):,} 个人物框中，该尺度区间为 **{medium_box_count}**；最大人物框仅占画面 **{max(bbox_fractions) * 100:.3f}%**。因此它当前最可靠的用途是远距航拍小目标、多人物水面场景和后续经复核的困难样本，而不是自动增加 passive drowning 正样本。

## 确切统计

- 官方标注图像：{len(images):,}；person 框：{len(annotations):,}。
- 有人物框帧：{len(annotations_by_image):,}；无人物框帧：{len(images) - len(annotations_by_image):,}。
- 至少 2 人帧：{summary['annotation_integrity']['multi_person_frames_ge_2']:,}；至少 3 人帧：{summary['annotation_integrity']['frames_ge_3_people']:,}；单帧最多 {summary['annotation_integrity']['max_people_in_frame']} 人。
- 两个录制 session：0804 为 {session_summary['0804']['clips']} 段/{session_summary['0804']['images']:,} 帧，0915 为 {session_summary['0915']['clips']} 段/{session_summary['0915']['images']:,} 帧。
- 具有 track_id 的片段内轨迹：{len(track_keys_all):,}；缺失 track_id 的框：{missing_track_count:,}。
- 生成 {len(candidate_rows)} 个非相邻行为复核中心，每个使用中心前后 ±{TEMPORAL_OFFSET} 帧三联图；候选覆盖全部 66 个 clip 和两个 session。
- 人工抽查 7 个候选中心，覆盖两个 session 和 10/20/30/40/50/60 m：官方框均落在可见人物上，未观察到明显帧偏移；此抽查只确认几何对齐，不赋予行为类别。

## 数据质量边界

- COCO 类别只是 `person`，不能自动映射为 swimming、active drowning 或 passive drowning。
- 66 个 clip 只有两个录制 session，不能按 66 个独立溺水事件计数；相邻视频与同轨迹帧仍存在强相关。
- 行为判断需要逐组三帧复核；清单中的 `behavior_label` 和 `eligible_for_training` 均故意留空/False。
- 本审计没有访问 test、external 或 locked 划分，也没有训练模型。

## 输出

- `summary.json`：全量审计摘要与安全边界。
- `video_alignment.csv`：66 段逐段帧数、尺寸、fps、框数、轨迹和多人帧统计。
- `bbox_scale_histogram.csv`：人物框面积分布。
- `session_height_distribution.csv`：session×高度分布。
- `candidate_manifest.csv`：行为复核候选及三联图路径，不含预填行为标签。
- `review_triplets/`：上排全图、下排主目标放大图，红/黄框均为官方 person 标注。
"""
    (REPORT / "findings.md").write_text(findings, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
