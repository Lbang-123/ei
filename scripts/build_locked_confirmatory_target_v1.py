#!/usr/bin/env python3
"""Build the locked target-centred confirmatory set and archived labels."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "drowning_locked_confirmatory_v3_candidates"
OUTPUT = ROOT / "datasets" / "drowning_locked_confirmatory_target_v1"
REPORT = ROOT / "reports" / "locked_confirmatory_target_v1"
YAML = ROOT / "data" / "drowning_locked_confirmatory_target_v1.yaml"
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


# Each tuple is (source frame index, x1, y1, x2, y2) in the 640x360 source.
# Boxes were placed from coordinate-grid review sheets without model feedback.
TRACKS: dict[str, list[list[tuple[int, float, float, float, float]]]] = {
    "DOD_100772891": [
        [(539, 70, 175, 315, 270), (609, 340, 175, 510, 265), (689, 545, 170, 640, 250)],
        [(1079, 225, 180, 290, 235), (1149, 230, 180, 290, 245), (1209, 195, 170, 280, 250)],
    ],
    "DOD_102364272": [
        [(300, 100, 90, 520, 215), (420, 85, 70, 610, 230)],
        [(435, 275, 20, 505, 360), (509, 340, 15, 625, 360), (584, 345, 175, 640, 360)],
        [(599, 365, 125, 640, 235), (689, 300, 130, 640, 250)],
        [(1439, 120, 55, 430, 235), (1454, 105, 55, 440, 240)],
        [(1469, 0, 65, 640, 360), (1633, 65, 65, 510, 360)],
        [(1648, 95, 50, 610, 360), (1768, 105, 55, 600, 360)],
    ],
    "DOD_110479995": [
        [(210, 345, 55, 575, 335), (280, 335, 80, 640, 270)],
        [(1728, 220, 85, 370, 220), (1768, 30, 40, 355, 155)],
    ],
    "DOD_110843934": [
        [(2697, 245, 180, 350, 275), (2787, 235, 155, 350, 255), (2913, 230, 150, 340, 250)],
    ],
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest().upper()


def select_track(stem: str, frame: int) -> list[tuple[int, float, float, float, float]]:
    matches = [track for track in TRACKS[stem] if track[0][0] <= frame <= track[-1][0]]
    if len(matches) != 1:
        raise ValueError(f"frame {stem}:{frame} matched {len(matches)} tracks")
    return matches[0]


def interpolate(
    track: list[tuple[int, float, float, float, float]], frame: int
) -> tuple[float, float, float, float]:
    if frame <= track[0][0]:
        return track[0][1:]
    if frame >= track[-1][0]:
        return track[-1][1:]
    for left, right in zip(track, track[1:]):
        if left[0] <= frame <= right[0]:
            ratio = (frame - left[0]) / (right[0] - left[0])
            return tuple(
                left[index] + ratio * (right[index] - left[index])
                for index in range(1, 5)
            )
    raise AssertionError(frame)


def crop_box(
    target: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = target
    target_width = x2 - x1
    target_height = y2 - y1
    desired_width = min(width, max(300.0, target_width * 1.55))
    desired_height = min(height, max(260.0, target_height * 1.55))
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    left = max(0.0, min(center_x - desired_width / 2, width - desired_width))
    top = max(0.0, min(center_y - desired_height / 2, height - desired_height))
    right = left + desired_width
    bottom = top + desired_height
    return (
        int(math.floor(left)),
        int(math.floor(top)),
        int(math.ceil(right)),
        int(math.ceil(bottom)),
    )


def keep(row: dict[str, str]) -> tuple[bool, str]:
    stem = row["source_stem"]
    frame = int(row["source_frame_index"])
    if stem == "DOD_110479995" and 1668 <= frame <= 1718:
        return False, "target localization obscured by entry bubbles"
    return True, "retained after geometry-oriented second pass"


def main() -> int:
    if OUTPUT.exists() or REPORT.exists() or YAML.exists():
        raise FileExistsError("final target-v1 artifact already exists; do not overwrite")
    images_dir = OUTPUT / "images" / "test"
    labels_dir = OUTPUT / "labels" / "test"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    with (SOURCE / "candidate_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    records: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    for row in rows:
        retained, reason = keep(row)
        if not retained:
            excluded.append(
                {
                    "source_stem": row["source_stem"],
                    "source_frame_index": row["source_frame_index"],
                    "class_name": row["intended_class_name"],
                    "decision": "exclude_before_label_freeze",
                    "reason": reason,
                    "model_feedback_used": "no",
                }
            )
            continue
        source_path = SOURCE / row["image"]
        frame = int(row["source_frame_index"])
        class_id = int(row["intended_class_id"])
        target = interpolate(select_track(row["source_stem"], frame), frame)
        with Image.open(source_path) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        if (width, height) != (640, 360):
            raise ValueError(f"unexpected source size for {source_path}: {(width, height)}")
        crop = crop_box(target, width, height)
        crop_image = image.crop(crop)
        output_name = source_path.name
        output_image = images_dir / output_name
        crop_image.save(output_image, quality=95, subsampling=0)

        cx1 = max(0.0, target[0] - crop[0])
        cy1 = max(0.0, target[1] - crop[1])
        cx2 = min(float(crop[2] - crop[0]), target[2] - crop[0])
        cy2 = min(float(crop[3] - crop[1]), target[3] - crop[1])
        crop_width, crop_height = crop_image.size
        xc = ((cx1 + cx2) / 2) / crop_width
        yc = ((cy1 + cy2) / 2) / crop_height
        bw = (cx2 - cx1) / crop_width
        bh = (cy2 - cy1) / crop_height
        if not all(0.0 <= value <= 1.0 for value in (xc, yc, bw, bh)):
            raise ValueError((source_path, xc, yc, bw, bh))
        output_label = labels_dir / f"{source_path.stem}.txt"
        output_label.write_text(
            f"{class_id} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}\n",
            encoding="utf-8",
        )
        records.append(
            {
                "image": output_image.relative_to(OUTPUT).as_posix(),
                "label": output_label.relative_to(OUTPUT).as_posix(),
                "source_image": source_path.relative_to(ROOT).as_posix(),
                "source_stem": row["source_stem"],
                "dvids_video_id": row["dvids_video_id"],
                "source_frame_index": frame,
                "timestamp_s": row["timestamp_s"],
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "source_width": width,
                "source_height": height,
                "target_x1": f"{target[0]:.3f}",
                "target_y1": f"{target[1]:.3f}",
                "target_x2": f"{target[2]:.3f}",
                "target_y2": f"{target[3]:.3f}",
                "crop_x1": crop[0],
                "crop_y1": crop[1],
                "crop_x2": crop[2],
                "crop_y2": crop[3],
                "crop_width": crop_width,
                "crop_height": crop_height,
                "yolo_xc": f"{xc:.8f}",
                "yolo_yc": f"{yc:.8f}",
                "yolo_w": f"{bw:.8f}",
                "yolo_h": f"{bh:.8f}",
                "source_sha256": digest(source_path),
                "image_sha256": digest(output_image),
                "label_sha256": digest(output_label),
                "annotation_method": "manual keyframes plus within-shot linear interpolation",
                "semantic_passes": 2,
                "model_feedback_used": "no",
                "page_url": row["page_url"],
            }
        )

    with (REPORT / "annotation_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (REPORT / "geometry_exclusions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(excluded[0]))
        writer.writeheader()
        writer.writerows(excluded)

    YAML.write_text(
        "path: ../datasets/drowning_locked_confirmatory_target_v1\n"
        "train: images/test\n"
        "val: images/test\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n",
        encoding="utf-8",
    )

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    source_counts: dict[str, int] = {}
    for row in records:
        class_counts[str(row["class_name"])] += 1
        stem = str(row["source_stem"])
        source_counts[stem] = source_counts.get(stem, 0) + 1
    summary = {
        "status": "labels_created_pending_overlay_geometry_review",
        "images": len(records),
        "labels": len(records),
        "instances": len(records),
        "class_counts": class_counts,
        "source_counts": source_counts,
        "geometry_exclusions": len(excluded),
        "semantic_passes": 2,
        "drowning_model_feedback_used": False,
        "evaluation_scope": "source-independent target-centred behavior instances",
        "full_scene_claim_authorized": False,
        "active_source_limitation": "37 adjacent frames from one capture session",
        "freeze_status": "pending visual overlay review and final digest",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

