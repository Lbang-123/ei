#!/usr/bin/env python3
"""Build an audited, provenance-preserving v7 pool from reviewed DVIDS intervals.

The outputs remain staging candidates: routing labels describe the reviewed
sequence, not final object annotations.  The script deliberately separates
physical frame count, visual groups, and independent productions so sequential
video frames cannot be presented as independent samples.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build_dvids_v7_candidate_pool import (
    cluster,
    difference_hash_image,
    reference_records,
    sha256,
    signature_image,
    signature_path,
)


ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "datasets" / "_staging" / "independent_sources_v7" / "videos"
OUTPUT = ROOT / "datasets" / "_staging" / "independent_sources_v7_candidate_pool"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "independent_sources_v7_candidate_pool"
PREVIOUS_POOL = ROOT / "datasets" / "_staging" / "dvids_v7_candidate_pool"
CLASS_NAMES = {1: "passive_rescue_candidate", 2: "water_activity_hard_negative"}


@dataclass(frozen=True)
class Interval:
    start_s: float
    end_s: float
    sample_fps: float
    routing_class: int
    rationale: str


@dataclass(frozen=True)
class Source:
    stem: str
    video_id: int
    title: str
    page_url: str
    date: str
    location: str
    production_group: str
    intervals: tuple[Interval, ...]


P = "staged static or supported victim during a reviewed rescue sequence"
H = "reviewed normal swimming, survival, floating, or active rescue lookalike"


SOURCES = (
    Source(
        "DOD_101673308", 338216, "MCIWS Course Pool Rescues",
        "https://www.dvidshub.net/video/338216/mciws-course-pool-rescues",
        "2014-05-08", "Camp Hansen, Okinawa, Japan", "MCIWS_Okinawa_2014",
        (
            Interval(41.5, 46.5, 4.0, 1, P),
            Interval(6.0, 16.0, 1.0, 2, H),
            Interval(26.5, 40.5, 1.0, 2, H),
            Interval(47.0, 59.5, 1.0, 2, H),
            Interval(64.0, 83.0, 1.0, 2, H),
            Interval(89.0, 113.0, 1.0, 2, H),
            Interval(119.0, 126.0, 1.0, 2, H),
        ),
    ),
    Source(
        "DOD_107754448", 745715, "Marine Corps Instructor of Water Survival Course",
        "https://www.dvidshub.net/video/745715/marine-corps-instructor-water-survival-course",
        "2020-03-19", "Parris Island, South Carolina, United States", "MCIWS_ParrisIsland_2020",
        (
            Interval(40.0, 45.5, 4.0, 1, P),
            Interval(57.5, 62.5, 4.0, 1, P),
            Interval(0.5, 16.0, 1.0, 2, H),
            Interval(23.5, 25.5, 1.0, 2, H),
            Interval(30.5, 38.0, 1.0, 2, H),
            Interval(46.5, 50.0, 1.0, 2, H),
            Interval(68.0, 76.0, 1.0, 2, H),
        ),
    ),
    Source(
        "DOD_111248665", 974586, "Marines and Sailors Conduct MCIWS Course 6-25",
        "https://www.dvidshub.net/video/974586/marines-and-sailors-conduct-mciws-course-6-25",
        "2025-08-01", "Miramar and Coronado, California, United States", "MCIWS_California_2025",
        (Interval(8.0, 33.0, 1.0, 2, H),),
    ),
    Source(
        "DOD_102129639", 379443, "Marine Corps Instructor for Water Survival Course",
        "https://www.dvidshub.net/video/379443/marine-corps-instructor-water-survival-course",
        "2012-09-01", "Camp Johnson, North Carolina, United States", "MCIWS_CampJohnson_2012",
        (
            Interval(9.0, 16.0, 1.0, 2, H), Interval(23.0, 58.0, 1.0, 2, H),
            Interval(69.0, 82.0, 1.0, 2, H), Interval(90.0, 99.0, 1.0, 2, H),
            Interval(108.0, 123.0, 1.0, 2, H), Interval(130.0, 150.0, 1.0, 2, H),
            Interval(156.0, 160.0, 1.0, 2, H), Interval(173.0, 201.0, 1.0, 2, H),
            Interval(218.0, 227.0, 1.0, 2, H), Interval(230.0, 234.0, 1.0, 2, H),
        ),
    ),
    Source(
        "DOD_111025212", 964270, "Water Survival Advanced Course",
        "https://www.dvidshub.net/video/964270/water-survival-advanced-course",
        "2025-05-01", "Camp Pendleton, California, United States", "WaterSurvival_Pendleton_2025",
        (
            Interval(40.0, 46.0, 4.0, 1, P), Interval(83.0, 89.0, 4.0, 1, P),
            Interval(10.0, 39.0, 1.0, 2, H), Interval(47.0, 58.0, 1.0, 2, H),
            Interval(90.0, 106.0, 1.0, 2, H),
        ),
    ),
    Source(
        "DOD_103130960", 454490, "New Lessons for Lifeguards",
        "https://www.dvidshub.net/video/454490/new-lessons-lifeguards",
        "2016-03-01", "South Korea", "Lifeguard_Korea_2016",
        (Interval(75.0, 80.0, 1.0, 2, H),),
    ),
    Source(
        "DOD_102006411", 364098, "Broll of Search and Rescue Training",
        "https://www.dvidshub.net/video/364098/broll-search-and-rescue-training",
        "2014-09-25", "Sasebo, Nagasaki, Japan", "SAR_Sasebo_2014",
        (
            Interval(110.0, 119.0, 4.0, 1, P),
            Interval(164.0, 190.0, 4.0, 1, P),
            Interval(200.0, 241.0, 2.0, 1, P),
            Interval(30.0, 60.0, 1.0, 2, H),
            Interval(120.0, 160.0, 1.0, 2, H),
            Interval(192.0, 199.0, 1.0, 2, H),
        ),
    ),
    Source(
        "DOD_110754889", 948430, "Marine Corps Water Survival School conducts training event",
        "https://www.dvidshub.net/video/948430/marine-corps-water-survival-school-conducts-training-event",
        "2024-09-19", "Camp Lejeune, North Carolina, United States", "MCWSS_Lejeune_2024",
        (
            Interval(0.0, 52.0, 1.0, 2, H), Interval(54.0, 64.0, 1.0, 2, H),
            Interval(215.0, 255.0, 1.0, 2, H),
        ),
    ),
    Source(
        "DOD_110872164", 955796, "Marine Corps Instructors of Water Survival Week One B-Roll",
        "https://www.dvidshub.net/video/955796/marine-corps-instructors-water-survival-week-one-b-roll",
        "2025-03-06", "Camp Johnson, North Carolina, United States", "MCWSS_CampJohnson_2025",
        (
            Interval(37.0, 45.0, 1.0, 2, H), Interval(60.0, 78.0, 1.0, 2, H),
            Interval(90.0, 145.0, 1.0, 2, H), Interval(160.0, 180.0, 1.0, 2, H),
        ),
    ),
)


def font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def previous_pool_records() -> list[dict[str, object]]:
    records = []
    manifest = PREVIOUS_POOL / "candidate_manifest.csv"
    if not manifest.is_file():
        return records
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            path = PREVIOUS_POOL / row["image"]
            records.append({
                "scope": "previous_dvids_candidate_pool",
                "path": path,
                "sha256": row["sha256"].upper(),
                "dhash": int(row["dhash"], 16),
            })
    return records


def write_review_sheets(rows: list[dict[str, object]], selected: set[int]) -> int:
    review_dir = REPORT / "selected_review_sheets"
    review_dir.mkdir(parents=True, exist_ok=True)
    chosen = [r for r in rows if int(r["candidate_index"]) in selected]
    columns, rows_per_sheet, tile_w, tile_h, label_h = 5, 4, 320, 180, 46
    per_sheet = columns * rows_per_sheet
    for sheet_index in range(math.ceil(len(chosen) / per_sheet)):
        canvas = Image.new("RGB", (columns * tile_w, rows_per_sheet * (tile_h + label_h)), "#111318")
        for offset, row in enumerate(chosen[sheet_index * per_sheet:(sheet_index + 1) * per_sheet]):
            with Image.open(OUTPUT / str(row["image"])) as opened:
                image = opened.convert("RGB")
                image.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (tile_w, tile_h + label_h), "black")
            tile.paste(image, ((tile_w - image.width) // 2, (tile_h - image.height) // 2))
            label = f'{row["source_stem"]} {float(row["timestamp_s"]):.2f}s {row["routing_class_name"]}'
            ImageDraw.Draw(tile).text((4, tile_h + 5), label, fill="white", font=font(13))
            canvas.paste(tile, ((offset % columns) * tile_w, (offset // columns) * (tile_h + label_h)))
        canvas.save(review_dir / f"sheet_{sheet_index + 1:03d}.jpg", quality=93)
    return math.ceil(len(chosen) / per_sheet)


def main() -> int:
    if (OUTPUT / "candidate_manifest.csv").exists() or (REPORT / "summary.json").exists():
        raise FileExistsError("completed outputs already exist; do not overwrite")
    image_dir = OUTPUT / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    hashes: list[int] = []
    dhashes: list[int] = []
    thumbs: list[np.ndarray] = []
    source_rows: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []

    for source in SOURCES:
        video = VIDEO_DIR / f"{source.stem}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise OSError(video)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        targets: dict[int, Interval] = {}
        for interval in source.intervals:
            sample = 0
            while True:
                index = int(round(interval.start_s * fps + sample * fps / interval.sample_fps))
                if index / fps > interval.end_s + 1e-9:
                    break
                prior = targets.get(index)
                if prior is not None and prior.routing_class != interval.routing_class:
                    raise ValueError(f"conflicting interval at {source.stem} frame {index}")
                targets[index] = interval
                sample += 1
        target_indices = sorted(targets)
        position = 0
        index = 0
        while position < len(target_indices):
            ok, frame = cap.read()
            if not ok:
                break
            target = target_indices[position]
            if index == target:
                interval = targets[index]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                mean = float(frame.mean())
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if mean < 20.0 or sharpness < 8.0:
                    excluded.append({"source_stem": source.stem, "frame_index": index,
                                     "timestamp_s": f"{index / fps:.6f}",
                                     "mean_intensity": f"{mean:.4f}",
                                     "laplacian_variance": f"{sharpness:.4f}",
                                     "reason": "black_fade_or_severely_blurred"})
                else:
                    name = f"indv7_{source.stem}_{index:07d}_{CLASS_NAMES[interval.routing_class]}.jpg"
                    path = image_dir / name
                    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(path)
                    with Image.open(path) as opened:
                        phash, thumb = signature_image(opened)
                        dhash = difference_hash_image(opened)
                    candidate_index = len(rows)
                    rows.append({
                        "candidate_index": candidate_index,
                        "image": path.relative_to(OUTPUT).as_posix(),
                        "source_stem": source.stem,
                        "dvids_video_id": source.video_id,
                        "source_frame_index": index,
                        "timestamp_s": f"{index / fps:.6f}",
                        "routing_class_id": interval.routing_class,
                        "routing_class_name": CLASS_NAMES[interval.routing_class],
                        "annotation_status": "reviewed_sequence_routing_hint_not_ground_truth",
                        "rationale": interval.rationale,
                        "production_group": source.production_group,
                        "page_url": source.page_url,
                        "sha256": sha256(path), "phash": f"{phash:016x}", "dhash": f"{dhash:016x}",
                        "mean_intensity": f"{mean:.4f}", "laplacian_variance": f"{sharpness:.4f}",
                    })
                    hashes.append(phash); dhashes.append(dhash); thumbs.append(thumb)
                position += 1
            index += 1
        cap.release()
        if position != len(target_indices):
            raise RuntimeError(f"decoded {position}/{len(target_indices)} for {source.stem}")
        source_rows.append({
            "source_stem": source.stem, "dvids_video_id": source.video_id, "title": source.title,
            "page_url": source.page_url, "date": source.date, "location": source.location,
            "production_group": source.production_group,
            "local_video": video.relative_to(ROOT).as_posix(), "local_video_sha256": sha256(video),
            "width": width, "height": height, "fps": f"{fps:.9f}", "frame_count": frame_count,
            "duration_s": f"{frame_count / fps:.6f}", "rights_page_marking": "PUBLIC DOMAIN",
            "rights_notice": "DVIDS copyright-page limitations, attribution, privacy/publicity, and non-endorsement terms retained",
        })

    conservative_roots, conservative_pairs = cluster(hashes, thumbs, 2, 4.0)
    strict_roots, strict_pairs = cluster(hashes, thumbs, 6, 12.0)
    cons_ids = {root: i for i, root in enumerate(sorted(set(conservative_roots)))}
    strict_ids = {root: i for i, root in enumerate(sorted(set(strict_roots)))}
    for i, row in enumerate(rows):
        row["conservative_cluster_id"] = cons_ids[conservative_roots[i]]
        row["strict_cluster_id"] = strict_ids[strict_roots[i]]
    strict_classes: dict[int, set[int]] = {}
    for i, root in enumerate(strict_roots):
        strict_classes.setdefault(root, set()).add(int(rows[i]["routing_class_id"]))
    mixed_roots = {root for root, classes in strict_classes.items() if len(classes) > 1}

    references = reference_records() + previous_pool_records()
    exact = {str(r["sha256"]) for r in references}
    shortlist = {ri for ri, ref in enumerate(references)
                 if any((dhash ^ int(ref["dhash"])).bit_count() <= 16 for dhash in dhashes)}
    ref_sigs = {ri: signature_path(Path(references[ri]["path"])) for ri in sorted(shortlist)}
    collisions: list[dict[str, object]] = []
    collision_indices: set[int] = set()
    for i, row in enumerate(rows):
        if str(row["sha256"]) in exact:
            collision_indices.add(i)
            collisions.append({"candidate_index": i, "image": row["image"], "collision_type": "exact_sha256",
                               "reference_scope": "one_or_more_references", "reference_image": "",
                               "phash_distance": 0, "rgb_mae": 0.0})
            continue
        best = None
        for ri, (ref_hash, ref_thumb) in ref_sigs.items():
            ref = references[ri]
            if (dhashes[i] ^ int(ref["dhash"])).bit_count() > 16:
                continue
            distance = (hashes[i] ^ ref_hash).bit_count()
            if distance > 6:
                continue
            mae = float(np.abs(thumbs[i].astype(np.int16) - ref_thumb.astype(np.int16)).mean())
            if mae <= 12.0 and (best is None or (distance, mae) < (best[0], best[1])):
                best = (distance, mae, str(ref["scope"]), Path(ref["path"]))
        if best is not None:
            collision_indices.add(i)
            collisions.append({"candidate_index": i, "image": row["image"],
                               "collision_type": "strict_phash_rgb_near_match", "reference_scope": best[2],
                               "reference_image": best[3].relative_to(ROOT).as_posix(),
                               "phash_distance": best[0], "rgb_mae": f"{best[1]:.4f}"})

    members: dict[int, list[int]] = {}
    for i, root in enumerate(conservative_roots):
        members.setdefault(root, []).append(i)
    selected: set[int] = set()
    for group in members.values():
        eligible = [i for i in group if strict_roots[i] not in mixed_roots and i not in collision_indices]
        if eligible:
            selected.add(max(eligible, key=lambda i: float(rows[i]["laplacian_variance"])))
    for i, row in enumerate(rows):
        reasons = []
        if strict_roots[i] in mixed_roots: reasons.append("strict_cluster_has_conflicting_routing_classes")
        if i in collision_indices: reasons.append("matches_existing_v6_locked_or_previous_pool")
        if i not in selected and not reasons: reasons.append("redundant_with_sharper_conservative_cluster_representative")
        row["diverse_subset_selected"] = str(i in selected).lower()
        row["selection_note"] = "selected" if i in selected else ";".join(reasons)

    def write_csv(path: Path, data: list[dict[str, object]], fields: list[str] | None = None):
        if not data and fields is None: return
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields or list(data[0]))
            writer.writeheader(); writer.writerows(data)

    write_csv(OUTPUT / "candidate_manifest.csv", rows)
    write_csv(REPORT / "source_manifest.csv", source_rows)
    write_csv(REPORT / "quality_exclusions.csv", excluded,
              ["source_stem", "frame_index", "timestamp_s", "mean_intensity", "laplacian_variance", "reason"])
    write_csv(REPORT / "reference_collisions.csv", collisions,
              ["candidate_index", "image", "collision_type", "reference_scope", "reference_image", "phash_distance", "rgb_mae"])
    selected_rows = [{k: v for k, v in row.items() if k != "phash"} for row in rows
                     if int(row["candidate_index"]) in selected]
    write_csv(REPORT / "diverse_subset_manifest.csv", selected_rows)
    sheet_count = write_review_sheets(rows, selected)

    physical_counts = {name: sum(r["routing_class_name"] == name for r in rows) for name in CLASS_NAMES.values()}
    selected_counts = {name: sum(r["routing_class_name"] == name and int(r["candidate_index"]) in selected for r in rows)
                       for name in CLASS_NAMES.values()}
    strict_counts = {name: len({strict_roots[i] for i, r in enumerate(rows) if r["routing_class_name"] == name})
                     for name in CLASS_NAMES.values()}
    source_selected = {s.stem: sum(r["source_stem"] == s.stem and int(r["candidate_index"]) in selected for r in rows)
                       for s in SOURCES}
    summary = {
        "status": "audited_candidate_pool_not_merged_not_final_ground_truth",
        "physical_candidate_frames": len(rows), "physical_routing_counts": physical_counts,
        "quality_exclusions": len(excluded), "asset_files": len(SOURCES),
        "independent_production_groups": len({s.production_group for s in SOURCES}),
        "conservative_visual_groups_phash2_rgb4": len(set(conservative_roots)),
        "strict_visual_groups_phash6_rgb12": len(set(strict_roots)),
        "strict_group_counts_by_routing_class": strict_counts,
        "conservative_confirmed_pairs": conservative_pairs, "strict_confirmed_pairs": strict_pairs,
        "strict_mixed_class_groups": len(mixed_roots), "reference_images_checked": len(references),
        "reference_signatures_loaded_after_dhash_prefilter": len(shortlist),
        "candidate_reference_collisions": len(collision_indices),
        "diverse_subset_frames": len(selected), "diverse_subset_routing_counts": selected_counts,
        "diverse_subset_by_source": source_selected, "review_sheet_count": sheet_count,
        "label_status": "sequence-level routing only; final boxes and overlays remain pending",
        "counting_rule": "publication claims must report production groups and visual groups, not only extracted frames",
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
