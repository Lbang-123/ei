#!/usr/bin/env python3
"""Build and audit a provenance-preserving DVIDS v7 candidate pool.

The output is deliberately not merged into the training set and the routing
classes are not ground-truth boxes.  Frames are sampled only from reviewed
behavior intervals, clustered for visual redundancy, and compared against the
frozen v6 data and the locked confirmatory set before a diverse subset is
recommended for annotation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "datasets" / "_sources" / "dvids_water_survival" / "videos"
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_v7_candidate_pool"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_v7_candidate_pool"
V6 = ROOT / "datasets" / "drowning_10k_multisource_v6"
LOCKED = ROOT / "datasets" / "drowning_locked_confirmatory_target_v1"
CLASS_NAMES = {1: "passive_drowning", 2: "swimming_hard_negative"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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
    intervals: tuple[Interval, ...]


# The two passive intervals are the only reviewed sequences whose visible
# behavior is static/floating.  The Station clips contain active rescue
# manoeuvres and are routed as swimming/rescue hard negatives, not drowning.
SOURCES = (
    Source(
        "DOD_107712989",
        742002,
        "Swim Survival Skills Training (S3T) - Buddy Assist - Rear approach",
        "https://www.dvidshub.net/video/742002/swim-survival-skills-training-s3t-buddy-assist-rear-approach",
        (
            Interval(
                4.25,
                19.75,
                5.0,
                1,
                "DVIDS description explicitly identifies a passive, unresponsive face-down victim",
            ),
        ),
    ),
    Source(
        "DOD_107713010",
        742006,
        "Swim Survival Skills Training (S3T) - Single Armpit tow",
        "https://www.dvidshub.net/video/742006/swim-survival-skills-training-s3t-single-armpit-tow",
        (
            Interval(
                1.00,
                22.75,
                4.0,
                1,
                "static victim supported and towed underwater; staged passive-rescue appearance",
            ),
            Interval(
                23.25,
                45.75,
                4.0,
                1,
                "face-up static victim towed at the surface; staged passive-rescue appearance",
            ),
        ),
    ),
    Source(
        "DOD_107731191",
        743330,
        "Swim Survival Skills Training (S3T) - Rescue a victim - Station 4",
        "https://www.dvidshub.net/video/743330/swim-survival-skills-training-s3t-rescue-victim-station-4",
        (
            Interval(
                1.50,
                8.75,
                5.0,
                2,
                "active rescue manoeuvres and assisted movement; drowning-lookalike hard negative",
            ),
        ),
    ),
    Source(
        "DOD_107731192",
        743331,
        "Swim Survival Skills Training (S3T) - Rescue a victim - Station 3",
        "https://www.dvidshub.net/video/743331/swim-survival-skills-training-s3t-rescue-victim-station-3",
        (
            Interval(
                1.00,
                8.75,
                5.0,
                2,
                "escape and tow instruction; drowning-lookalike hard negative",
            ),
        ),
    ),
    Source(
        "DOD_107731193",
        743332,
        "Swim Survival Skills Training (S3T) - Rescue a victim - Station 2",
        "https://www.dvidshub.net/video/743332/swim-survival-skills-training-s3t-rescue-victim-station-2",
        (
            Interval(
                1.50,
                9.50,
                5.0,
                2,
                "escape and tow instruction; drowning-lookalike hard negative",
            ),
        ),
    ),
    Source(
        "DOD_107731194",
        743333,
        "Swim Survival Skills Training (S3T) - Rescue a victim - Station 1",
        "https://www.dvidshub.net/video/743333/swim-survival-skills-training-s3t-rescue-victim-station-1",
        (
            Interval(
                0.25,
                9.50,
                5.0,
                2,
                "active surface and underwater rescue; drowning-lookalike hard negative",
            ),
        ),
    ),
)


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest().upper()


def signature_image(image: Image.Image) -> tuple[int, np.ndarray]:
    rgb = np.asarray(
        image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    coefficients = cv2.dct(grayscale)[:8, :8].reshape(-1)
    median = float(np.median(coefficients[1:]))
    value = 0
    for bit in coefficients > median:
        value = (value << 1) | int(bit)
    return value, rgb


def signature_path(path: Path) -> tuple[int, np.ndarray]:
    with Image.open(path) as image:
        return signature_image(image)


def difference_hash_image(image: Image.Image) -> int:
    grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(
                pixels[offset + column] > pixels[offset + column + 1]
            )
    return value


def cluster(
    hashes: list[int],
    thumbnails: list[np.ndarray],
    phash_threshold: int,
    rgb_mae_threshold: float,
) -> tuple[list[int], int]:
    union_find = UnionFind(len(hashes))
    confirmed_pairs = 0
    signed = np.stack(thumbnails).astype(np.int16)
    for left in range(len(hashes)):
        for right in range(left + 1, len(hashes)):
            distance = (hashes[left] ^ hashes[right]).bit_count()
            if distance > phash_threshold:
                continue
            mae = float(np.abs(signed[left] - signed[right]).mean())
            if mae <= rgb_mae_threshold:
                union_find.union(left, right)
                confirmed_pairs += 1
    roots = [union_find.find(index) for index in range(len(hashes))]
    return roots, confirmed_pairs


def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def write_review_sheets(rows: list[dict[str, object]], selected: set[int]) -> int:
    review_dir = REPORT / "selected_review_sheets"
    review_dir.mkdir(parents=True)
    chosen = [row for row in rows if int(row["candidate_index"]) in selected]
    columns, rows_per_sheet = 5, 4
    tile_width, tile_height, label_height = 320, 180, 44
    per_sheet = columns * rows_per_sheet
    label_font = font(14)
    sheet_count = math.ceil(len(chosen) / per_sheet)
    for sheet_index in range(sheet_count):
        canvas = Image.new(
            "RGB",
            (columns * tile_width, rows_per_sheet * (tile_height + label_height)),
            "#101216",
        )
        subset = chosen[sheet_index * per_sheet : (sheet_index + 1) * per_sheet]
        for offset, row in enumerate(subset):
            path = OUTPUT / str(row["image"])
            with Image.open(path) as opened:
                image = opened.convert("RGB")
                image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (tile_width, tile_height + label_height), "black")
            tile.paste(
                image,
                ((tile_width - image.width) // 2, (tile_height - image.height) // 2),
            )
            label = (
                f'{row["source_stem"]} f{row["source_frame_index"]} '
                f'{row["routing_class_name"]}'
            )
            ImageDraw.Draw(tile).text(
                (5, tile_height + 5), label, fill="white", font=label_font
            )
            x = (offset % columns) * tile_width
            y = (offset // columns) * (tile_height + label_height)
            canvas.paste(tile, (x, y))
        canvas.save(review_dir / f"sheet_{sheet_index + 1:03d}.jpg", quality=93)
    return sheet_count


def reference_records() -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    v6_manifest = (
        ROOT / "reports" / "drowning_10k_multisource_v6_audit" / "image_manifest.csv"
    )
    with v6_manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result.append(
                {
                    "scope": f'v6_{row["split"]}',
                    "path": V6 / row["image_path"],
                    "sha256": row["sha256"].upper(),
                    "dhash": int(row["dhash"], 16),
                }
            )
    locked_manifest = (
        ROOT / "reports" / "locked_confirmatory_target_v1" / "annotation_manifest.csv"
    )
    with locked_manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            path = LOCKED / row["image"]
            with Image.open(path) as image:
                difference_hash = difference_hash_image(image)
            result.append(
                {
                    "scope": "locked_confirmatory",
                    "path": path,
                    "sha256": row["image_sha256"].upper(),
                    "dhash": difference_hash,
                }
            )
    return result


def main() -> int:
    final_markers = (OUTPUT / "candidate_manifest.csv", REPORT / "summary.json")
    if any(path.exists() for path in final_markers):
        raise FileExistsError("completed candidate outputs already exist; do not overwrite")
    image_dir = OUTPUT / "images" / "train"
    # An interrupted reference audit may leave only deterministic extracted
    # frames.  Reusing those paths is safe because each frame is decoded again
    # from the archived source and its digest is recomputed below.
    image_dir.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    candidate_rows: list[dict[str, object]] = []
    hashes: list[int] = []
    difference_hashes: list[int] = []
    thumbnails: list[np.ndarray] = []
    source_rows: list[dict[str, object]] = []
    black_exclusions: list[dict[str, object]] = []

    for source in SOURCES:
        video_path = VIDEO_DIR / f"{source.stem}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise OSError(f"could not open {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        duration_s = frame_count / fps

        targets: dict[int, Interval] = {}
        for interval in source.intervals:
            sample = 0
            while True:
                frame_index = int(
                    round(interval.start_s * fps + sample * fps / interval.sample_fps)
                )
                timestamp_s = frame_index / fps
                if timestamp_s > interval.end_s + 1e-9:
                    break
                targets.setdefault(frame_index, interval)
                sample += 1

        target_indices = sorted(targets)
        target_position = 0
        frame_index = 0
        while target_position < len(target_indices):
            ok, frame = capture.read()
            if not ok:
                break
            target_index = target_indices[target_position]
            if frame_index == target_index:
                interval = targets[target_index]
                mean_intensity = float(frame.mean())
                if mean_intensity < 20.0:
                    black_exclusions.append(
                        {
                            "source_stem": source.stem,
                            "source_frame_index": frame_index,
                            "timestamp_s": f"{frame_index / fps:.6f}",
                            "reason": "black_or_fade_frame",
                            "mean_intensity": f"{mean_intensity:.4f}",
                        }
                    )
                else:
                    filename = (
                        f"dvidsv7_{source.stem}_{frame_index:07d}_"
                        f"{CLASS_NAMES[interval.routing_class]}.jpg"
                    )
                    output_path = image_dir / filename
                    if not cv2.imwrite(
                        str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
                    ):
                        capture.release()
                        raise OSError(f"failed to write {output_path}")
                    with Image.open(output_path) as image:
                        image_hash, thumbnail = signature_image(image)
                        difference_hash = difference_hash_image(image)
                    sharpness = float(
                        cv2.Laplacian(
                            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F
                        ).var()
                    )
                    index = len(candidate_rows)
                    candidate_rows.append(
                        {
                            "candidate_index": index,
                            "image": output_path.relative_to(OUTPUT).as_posix(),
                            "source_stem": source.stem,
                            "dvids_video_id": source.video_id,
                            "source_frame_index": frame_index,
                            "timestamp_s": f"{frame_index / fps:.6f}",
                            "routing_class_id": interval.routing_class,
                            "routing_class_name": CLASS_NAMES[interval.routing_class],
                            "annotation_status": "routing_hint_not_ground_truth",
                            "rationale": interval.rationale,
                            "production_group": "S3T_2020_same_pool_production",
                            "page_url": source.page_url,
                            "sha256": sha256(output_path),
                            "phash": f"{image_hash:016x}",
                            "dhash": f"{difference_hash:016x}",
                            "mean_intensity": f"{mean_intensity:.4f}",
                            "laplacian_variance": f"{sharpness:.4f}",
                        }
                    )
                    hashes.append(image_hash)
                    difference_hashes.append(difference_hash)
                    thumbnails.append(thumbnail)
                target_position += 1
            frame_index += 1
        capture.release()
        if target_position != len(target_indices):
            raise RuntimeError(
                f"decoded {target_position}/{len(target_indices)} samples for {source.stem}"
            )
        source_rows.append(
            {
                "source_stem": source.stem,
                "dvids_video_id": source.video_id,
                "title": source.title,
                "page_url": source.page_url,
                "local_video": video_path.relative_to(ROOT).as_posix(),
                "local_video_sha256": sha256(video_path),
                "width": width,
                "height": height,
                "fps": f"{fps:.9f}",
                "frame_count": frame_count,
                "duration_s": f"{duration_s:.6f}",
                "rights_page_marking": "PUBLIC DOMAIN",
                "rights_notice": (
                    "DVIDS limitations apply; retain attribution and non-endorsement disclaimer; "
                    "public posting does not waive portrayed individuals' privacy/publicity rights"
                ),
                "production_group": "S3T_2020_same_pool_production",
            }
        )

    conservative_roots, conservative_pairs = cluster(hashes, thumbnails, 2, 4.0)
    strict_roots, strict_pairs = cluster(hashes, thumbnails, 6, 12.0)
    conservative_ids = {
        root: cluster_id for cluster_id, root in enumerate(sorted(set(conservative_roots)))
    }
    strict_ids = {root: cluster_id for cluster_id, root in enumerate(sorted(set(strict_roots)))}
    for index, row in enumerate(candidate_rows):
        row["conservative_cluster_id"] = conservative_ids[conservative_roots[index]]
        row["strict_cluster_id"] = strict_ids[strict_roots[index]]

    strict_classes: dict[int, set[int]] = {}
    for index, root in enumerate(strict_roots):
        strict_classes.setdefault(root, set()).add(
            int(candidate_rows[index]["routing_class_id"])
        )
    ambiguous_strict_roots = {
        root for root, classes in strict_classes.items() if len(classes) > 1
    }

    references = reference_records()
    reference_exact = {str(item["sha256"]) for item in references}
    # The v6 audit already archives dHash for every image.  Use a deliberately
    # loose dHash band only as an I/O prefilter, then confirm collisions with
    # the same pHash+RGB test used by the strict diversity audit.
    shortlisted_reference_indices = {
        reference_index
        for reference_index, reference in enumerate(references)
        if any(
            (candidate_hash ^ int(reference["dhash"])).bit_count() <= 16
            for candidate_hash in difference_hashes
        )
    }
    reference_signatures: dict[int, tuple[int, np.ndarray]] = {}
    for position, reference_index in enumerate(
        sorted(shortlisted_reference_indices), start=1
    ):
        path = Path(references[reference_index]["path"])
        reference_signatures[reference_index] = signature_path(path)
        if position % 500 == 0 or position == len(shortlisted_reference_indices):
            print(
                f"signed shortlisted references {position}/"
                f"{len(shortlisted_reference_indices)}",
                flush=True,
            )
    collision_rows: list[dict[str, object]] = []
    collision_indices: set[int] = set()
    for index, row in enumerate(candidate_rows):
        if str(row["sha256"]) in reference_exact:
            collision_indices.add(index)
            collision_rows.append(
                {
                    "candidate_index": index,
                    "image": row["image"],
                    "collision_type": "exact_sha256",
                    "reference_scope": "one_or_more_references",
                    "reference_image": "",
                    "phash_distance": 0,
                    "rgb_mae": 0.0,
                }
            )
            continue
        best: tuple[int, float, str, Path] | None = None
        for reference_index, (reference_hash, reference_thumb) in reference_signatures.items():
            reference = references[reference_index]
            if (
                difference_hashes[index] ^ int(reference["dhash"])
            ).bit_count() > 16:
                continue
            distance = (hashes[index] ^ reference_hash).bit_count()
            if distance > 6:
                continue
            mae = float(
                np.abs(
                    thumbnails[index].astype(np.int16)
                    - reference_thumb.astype(np.int16)
                ).mean()
            )
            if mae > 12.0:
                continue
            if best is None or (distance, mae) < (best[0], best[1]):
                best = (
                    distance,
                    mae,
                    str(reference["scope"]),
                    Path(reference["path"]),
                )
        if best is not None:
            collision_indices.add(index)
            collision_rows.append(
                {
                    "candidate_index": index,
                    "image": row["image"],
                    "collision_type": "strict_phash_rgb_near_match",
                    "reference_scope": best[2],
                    "reference_image": best[3].relative_to(ROOT).as_posix(),
                    "phash_distance": best[0],
                    "rgb_mae": f"{best[1]:.4f}",
                }
            )

    conservative_members: dict[int, list[int]] = {}
    for index, root in enumerate(conservative_roots):
        conservative_members.setdefault(root, []).append(index)
    selected: set[int] = set()
    for members in conservative_members.values():
        eligible = [
            index
            for index in members
            if strict_roots[index] not in ambiguous_strict_roots
            and index not in collision_indices
        ]
        if not eligible:
            continue
        selected.add(
            max(
                eligible,
                key=lambda index: float(candidate_rows[index]["laplacian_variance"]),
            )
        )

    for index, row in enumerate(candidate_rows):
        reasons = []
        if strict_roots[index] in ambiguous_strict_roots:
            reasons.append("strict_cluster_has_conflicting_routing_classes")
        if index in collision_indices:
            reasons.append("matches_existing_v6_or_locked_reference")
        if index not in selected and not reasons:
            reasons.append("redundant_with_sharper_conservative_cluster_representative")
        row["diverse_subset_selected"] = str(index in selected).lower()
        row["selection_note"] = "selected" if index in selected else ";".join(reasons)

    fields = list(candidate_rows[0])
    with (OUTPUT / "candidate_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidate_rows)
    with (REPORT / "source_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    if black_exclusions:
        with (REPORT / "black_frame_exclusions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(black_exclusions[0]))
            writer.writeheader()
            writer.writerows(black_exclusions)
    with (REPORT / "reference_collisions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fieldnames = (
            list(collision_rows[0])
            if collision_rows
            else [
                "candidate_index",
                "image",
                "collision_type",
                "reference_scope",
                "reference_image",
                "phash_distance",
                "rgb_mae",
            ]
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(collision_rows)

    selected_rows = [
        {key: value for key, value in row.items() if key not in {"phash"}}
        for row in candidate_rows
        if int(row["candidate_index"]) in selected
    ]
    with (REPORT / "diverse_subset_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        if selected_rows:
            writer = csv.DictWriter(handle, fieldnames=list(selected_rows[0]))
            writer.writeheader()
            writer.writerows(selected_rows)

    sheet_count = write_review_sheets(candidate_rows, selected)
    physical_counts = {
        name: sum(row["routing_class_name"] == name for row in candidate_rows)
        for name in CLASS_NAMES.values()
    }
    selected_counts = {
        name: sum(
            row["routing_class_name"] == name
            and int(row["candidate_index"]) in selected
            for row in candidate_rows
        )
        for name in CLASS_NAMES.values()
    }
    strict_group_counts = {
        name: len(
            {
                strict_roots[index]
                for index, row in enumerate(candidate_rows)
                if row["routing_class_name"] == name
            }
        )
        for name in CLASS_NAMES.values()
    }
    summary = {
        "status": "candidate_pool_audited_not_merged_not_ground_truth",
        "physical_candidate_frames": len(candidate_rows),
        "physical_routing_counts": physical_counts,
        "black_or_fade_exclusions": len(black_exclusions),
        "asset_files": len(SOURCES),
        "independent_production_groups": 1,
        "production_group_warning": (
            "All six assets are from the same S3T 2020 pool production; file count must not be reported as independent scene count."
        ),
        "conservative_visual_groups_phash2_rgb4": len(set(conservative_roots)),
        "conservative_confirmed_pairs": conservative_pairs,
        "strict_visual_groups_phash6_rgb12": len(set(strict_roots)),
        "strict_group_counts_by_routing_class": strict_group_counts,
        "strict_confirmed_pairs": strict_pairs,
        "strict_mixed_class_groups": len(ambiguous_strict_roots),
        "reference_images_checked": len(references),
        "reference_signatures_loaded_after_dhash_prefilter": len(
            shortlisted_reference_indices
        ),
        "candidate_reference_collisions": len(collision_indices),
        "diverse_subset_frames": len(selected),
        "diverse_subset_routing_counts": selected_counts,
        "review_sheet_count": sheet_count,
        "label_status": (
            "Routing classes passed behavior-interval review, but bounding-box annotation and overlay QA are intentionally pending."
        ),
        "publication_value": (
            "Useful as a small same-domain passive/rescue supplement; insufficient by itself to satisfy the cross-source diversity target."
        ),
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
