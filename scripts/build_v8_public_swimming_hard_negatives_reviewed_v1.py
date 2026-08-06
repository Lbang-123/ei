"""Build a reviewed swimming hard-negative candidate pack from public videos.

Eight sparse frames from three independent DVIDS events are admitted only
after source verification, V7 confusion mining, and five-frame temporal review.
Every admitted subject is intentional swimming/water-survival activity (class
2), not passive drowning.  The pack remains in staging and is not merged into
any train/val/test split by this script.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FRAMES = (
    ROOT
    / "datasets"
    / "_staging"
    / "v8_crowded_pool_public_video_visual_review_v1"
    / "frames"
)
OUTPUT = (
    ROOT
    / "datasets"
    / "_staging"
    / "v8_public_swimming_hard_negatives_reviewed_v1"
)
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_swimming_hard_negatives_reviewed_v1"
)
TRAIN_PROVENANCE = (
    ROOT / "reports" / "drowning_v8_conservative_ab_views" / "A" / "provenance.csv"
)
SOURCE_MANIFEST = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "crowded_pool_public_video_candidates_v1"
    / "source_manifest.csv"
)
TEMPORAL_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "crowded_pool_hard_negative_temporal_review_v1"
)


# xyxy coordinates are visually reviewed at the source frame resolution.
# The DOD_111035750 frame uses the seven visually accepted V7 class-2 boxes;
# the other boxes were tightened manually after temporal review.
SELECTIONS = (
    {
        "source_id": "DOD_105241449",
        "timestamp_s": 8.0,
        "size": (1024, 576),
        "boxes_xyxy": ((0, 282, 112, 470), (287, 255, 514, 522), (535, 242, 921, 576)),
        "note": "three intentional underwater swimmers; directed limb and body motion visible from t=6--10 s",
    },
    {
        "source_id": "DOD_105241449",
        "timestamp_s": 24.0,
        "size": (1024, 576),
        "boxes_xyxy": ((0, 42, 620, 576), (690, 205, 1013, 449), (0, 154, 279, 311), (893, 350, 1024, 576)),
        "note": "intentional underwater qualification swimmers; body translation and posture changes visible from t=22--26 s",
    },
    {
        "source_id": "DOD_105241449",
        "timestamp_s": 120.0,
        "size": (1024, 576),
        "boxes_xyxy": ((0, 220, 183, 576), (351, 82, 1024, 576)),
        "note": "two intentional swimmers; propulsion and direction change visible from t=118--122 s",
    },
    {
        "source_id": "DOD_105241449",
        "timestamp_s": 128.0,
        "size": (1024, 576),
        "boxes_xyxy": ((0, 177, 191, 527), (212, 52, 780, 530), (716, 117, 926, 427)),
        "note": "three intentional swimmers; full-body forward movement visible from t=126--130 s",
    },
    {
        "source_id": "DOD_105241449",
        "timestamp_s": 152.0,
        "size": (1024, 576),
        "boxes_xyxy": ((46, 14, 446, 576), (596, 67, 1000, 576)),
        "note": "two intentional swimmers in bubbles; coordinated leg and torso movement visible from t=150--154 s",
    },
    {
        "source_id": "DOD_105241449",
        "timestamp_s": 184.0,
        "size": (1024, 576),
        "boxes_xyxy": ((72, 95, 604, 576),),
        "note": "primary intentional swimmer; arm motion and ascent to the surface visible from t=182--186 s",
    },
    {
        "source_id": "DOD_105990766",
        "timestamp_s": 384.0,
        "size": (1024, 576),
        "boxes_xyxy": ((300, 40, 675, 320),),
        "note": "single submerged swimmer under reflections; forward motion and following swimmers visible from t=382--386 s",
    },
    {
        "source_id": "DOD_111035750",
        "timestamp_s": 72.0,
        "size": (1920, 1080),
        "boxes_yolo": (
            (0.624479, 0.315278, 0.059375, 0.0990741),
            (0.861979, 0.909722, 0.276042, 0.180556),
            (0.946875, 0.500463, 0.10625, 0.236111),
            (0.511979, 0.442593, 0.123958, 0.188889),
            (0.702604, 0.456019, 0.194792, 0.171296),
            (0.0830729, 0.397222, 0.161979, 0.15),
            (0.21224, 0.511574, 0.221354, 0.232407),
        ),
        "note": "seven intentional combat-water-survival swimmers; V7 boxes visually reviewed against the full-resolution frame",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def yolo_from_xyxy(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Invalid xyxy box {box} for {width}x{height}")
    return (
        (left + right) / (2 * width),
        (top + bottom) / (2 * height),
        (right - left) / width,
        (bottom - top) / height,
    )


def xyxy_from_yolo(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return (
        round((x - w / 2) * width),
        round((y - h / 2) * height),
        round((x + w / 2) * width),
        round((y + h / 2) * height),
    )


def overlay(
    image_path: Path,
    boxes: tuple[tuple[float, float, float, float], ...],
    target: Path,
) -> None:
    with Image.open(image_path).convert("RGB") as image:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        for index, box in enumerate(boxes, 1):
            left, top, right, bottom = xyxy_from_yolo(box, image.width, image.height)
            draw.rectangle((left, top, right, bottom), outline=(255, 64, 64), width=4)
            draw.rectangle((left, max(0, top - 18), left + 96, top), fill=(255, 64, 64))
            draw.text((left + 4, max(0, top - 15)), f"{index}: swimming", fill="white", font=font)
        image.save(target, quality=94)


def contact_sheet(overlays: list[Path], target: Path) -> None:
    thumb_w, thumb_h, caption_h = 512, 288, 28
    columns = 2
    rows = (len(overlays) + columns - 1) // columns
    canvas = Image.new("RGB", (thumb_w * columns, (thumb_h + caption_h) * rows), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, path in enumerate(overlays):
        with Image.open(path).convert("RGB") as source:
            source.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            left = (index % columns) * thumb_w
            top = (index // columns) * (thumb_h + caption_h)
            canvas.paste(source, (left + (thumb_w - source.width) // 2, top))
        draw.text((left + 5, top + thumb_h + 5), path.stem, fill="black", font=font)
    canvas.save(target, quality=94)


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite reviewed hard-negative pack")
    source_records = {
        row["source_id"]: row
        for row in csv.DictReader(SOURCE_MANIFEST.open(encoding="utf-8-sig"))
    }
    known_train_hashes = {
        row["source_image_sha256"].upper()
        for row in csv.DictReader(TRAIN_PROVENANCE.open(encoding="utf-8-sig"))
        if row["source_image_sha256"]
    }
    image_dir = OUTPUT / "images"
    label_dir = OUTPUT / "labels"
    overlay_dir = REPORT / "overlays"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    overlay_dir.mkdir(parents=True)

    records: list[dict[str, object]] = []
    observed_hashes: set[str] = set()
    overlays: list[Path] = []
    for selection in SELECTIONS:
        source_id = str(selection["source_id"])
        timestamp_s = float(selection["timestamp_s"])
        source = (
            SOURCE_FRAMES
            / source_id
            / f"{source_id}_t{timestamp_s:08.3f}.jpg"
        )
        if not source.is_file():
            raise FileNotFoundError(source)
        with Image.open(source) as image:
            observed_size = image.size
        expected_size = tuple(selection["size"])
        if observed_size != expected_size:
            raise ValueError(f"Unexpected size for {source}: {observed_size}")
        width, height = observed_size
        if "boxes_xyxy" in selection:
            boxes = tuple(
                yolo_from_xyxy(tuple(box), width, height)
                for box in selection["boxes_xyxy"]
            )
        else:
            boxes = tuple(tuple(box) for box in selection["boxes_yolo"])
        for box in boxes:
            if not all(0.0 <= value <= 1.0 for value in box) or box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"Invalid YOLO box for {source}: {box}")

        stem = f"v8hard_{source_id}_t{timestamp_s:08.3f}".replace(".", "p")
        output_image = image_dir / f"{stem}.jpg"
        output_label = label_dir / f"{stem}.txt"
        shutil.copy2(source, output_image)
        output_label.write_text(
            "".join(
                f"2 {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
                for x, y, w, h in boxes
            ),
            encoding="utf-8",
        )
        image_hash = sha256(output_image)
        if image_hash in observed_hashes:
            raise RuntimeError(f"Duplicate within pack: {source}")
        if image_hash in known_train_hashes:
            raise RuntimeError(f"Exact collision with conservative train pool: {source}")
        observed_hashes.add(image_hash)
        target_overlay = overlay_dir / f"{stem}.jpg"
        overlay(output_image, boxes, target_overlay)
        overlays.append(target_overlay)

        source_record = source_records[source_id]
        records.append(
            {
                "stem": stem,
                "source_id": source_id,
                "video_id": source_record["video_id"],
                "event_group": source_record["event_group"],
                "timestamp_s": timestamp_s,
                "page_url": source_record["page_url"],
                "page_license_mark": source_record["page_license_mark"],
                "source_video_sha256": source_record["sha256"],
                "source_frame": str(source.relative_to(ROOT)),
                "source_frame_sha256": sha256(source),
                "output_image": str(output_image.relative_to(ROOT)),
                "output_image_sha256": image_hash,
                "output_label": str(output_label.relative_to(ROOT)),
                "output_label_sha256": sha256(output_label),
                "class_id": 2,
                "class_name": "swimming",
                "instances": len(boxes),
                "temporal_evidence": selection["note"],
                "review_status": "accepted_hard_negative_staging_only",
                "training_eligible": True,
            }
        )

    with (REPORT / "reviewed_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    contact_sheet(overlays, REPORT / "overlay_contact_sheet.jpg")
    group_counts = Counter(str(record["event_group"]) for record in records)
    summary = {
        "status": "REVIEWED_SWIMMING_HARD_NEGATIVE_PACK_READY_NOT_MERGED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "images": len(records),
        "labels": len(records),
        "swimming_instances": sum(int(record["instances"]) for record in records),
        "independent_event_groups": len(group_counts),
        "images_by_event_group": dict(sorted(group_counts.items())),
        "source_rights": "DVIDS page marked Public Domain; retain provenance and non-endorsement notice",
        "selection_method": "V7 confusion mining plus five-frame temporal semantic review",
        "annotation_policy": "label selected visible waterborne subjects; omit only tiny distant or severely truncated background people",
        "exact_collision_with_conservative_train_pool": False,
        "automatic_behavior_labels": False,
        "protected_splits_accessed": False,
        "training_data_modified": False,
        "temporal_review_report": str(TEMPORAL_REPORT.relative_to(ROOT)),
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
