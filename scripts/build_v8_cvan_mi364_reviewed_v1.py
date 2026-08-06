"""Build a sparse, reviewed MI-364 training-candidate pack.

Three frames are retained from one verified CC BY 3.0 event.  They remain a
separate source group and are not merged into any train/validation split here.
All boxes are manual and overlay-reviewed; model predictions are not copied.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "_staging" / "v8_cvan_mi364_original_candidates_v1" / "images"
OUTPUT = ROOT / "datasets" / "_staging" / "v8_cvan_mi364_reviewed_v1"
REPORT = ROOT / "reports" / "data_expansion_v8_review" / "cvan_mi364_reviewed_v1"
REFERENCE_TRAIN = ROOT / "datasets" / "_generated" / "drowning_v8_conservative_ab_views" / "A" / "images" / "train"

# class_id, x1, y1, x2, y2, semantic note; coordinates are on 720x480 frames.
SELECTION = {
    "CVAN_MI-364_t052.000.jpg": [
        (1, 194, 176, 596, 332, "motionless isolated victim in thermal/flotation suit"),
    ],
    "CVAN_MI-364_t092.000.jpg": [
        (1, 440, 232, 664, 331, "motionless victim before rescue contact"),
        (2, 164, 112, 251, 234, "self-propelled rescuer approaching victim"),
    ],
    "CVAN_MI-364_t098.000.jpg": [
        (1, 354, 265, 524, 361, "motionless victim during rescue contact"),
        (2, 288, 222, 399, 345, "active rescuer making contact"),
    ],
}
TIMESTAMPS = {
    "CVAN_MI-364_t052.000.jpg": 52.0,
    "CVAN_MI-364_t092.000.jpg": 92.0,
    "CVAN_MI-364_t098.000.jpg": 98.0,
}
SOURCE_VIDEO_SHA256 = "803FA67914848059F579BC8FBF5B1A322115D01C0EE66886B721219DF345DA5E"
COLORS = {1: (255, 64, 64), 2: (40, 200, 255)}
NAMES = {1: "passive_drowning", 2: "swimming"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def dhash(path: Path) -> int:
    with Image.open(path).convert("L") as image:
        resized = image.resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(resized.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite reviewed MI-364 pack")
    if not REFERENCE_TRAIN.is_dir():
        raise FileNotFoundError(REFERENCE_TRAIN)
    images_out = OUTPUT / "images"
    labels_out = OUTPUT / "labels"
    overlays = REPORT / "overlays"
    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)
    overlays.mkdir(parents=True)

    reference_hashes = {sha256(path) for path in REFERENCE_TRAIN.iterdir() if path.is_file()}
    rows: list[dict[str, object]] = []
    label_counts = {0: 0, 1: 0, 2: 0}
    selected_hashes: set[str] = set()
    for image_name, boxes in SELECTION.items():
        source = SOURCE / image_name
        if not source.is_file():
            raise FileNotFoundError(source)
        image_hash = sha256(source)
        if image_hash in reference_hashes:
            raise RuntimeError(f"Exact reference-train collision: {image_name}")
        if image_hash in selected_hashes:
            raise RuntimeError(f"Duplicate selected image: {image_name}")
        selected_hashes.add(image_hash)
        target_image = images_out / image_name
        shutil.copy2(source, target_image)

        yolo_lines: list[str] = []
        with Image.open(source).convert("RGB") as image:
            if image.size != (720, 480):
                raise RuntimeError(f"Unexpected frame size for {image_name}: {image.size}")
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default()
            passive_area: list[float] = []
            for class_id, x1, y1, x2, y2, note in boxes:
                if class_id not in NAMES:
                    raise RuntimeError(f"Unsupported class {class_id}")
                if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                    raise RuntimeError(f"Out-of-range box for {image_name}")
                x_center = ((x1 + x2) / 2) / image.width
                y_center = ((y1 + y2) / 2) / image.height
                width = (x2 - x1) / image.width
                height = (y2 - y1) / image.height
                area_percent = 100 * width * height
                if class_id == 1:
                    passive_area.append(area_percent)
                yolo_lines.append(
                    f"{class_id} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
                )
                label_counts[class_id] += 1
                draw.rectangle((x1, y1, x2, y2), outline=COLORS[class_id], width=4)
                label = f"{class_id} {NAMES[class_id]}"
                text_box = draw.textbbox((x1, y1), label, font=font)
                draw.rectangle(text_box, fill=COLORS[class_id])
                draw.text((x1, y1), label, fill="black", font=font)
                rows.append(
                    {
                        "image": image_name,
                        "timestamp_s": TIMESTAMPS[image_name],
                        "source_id": "CVAN_MI-364",
                        "source_group": "CVAN_MI_364_single_1989_training_event",
                        "event_group": "CVAN_MI-364_1989_near_drowning_simulation",
                        "source_page_url": "https://archive.org/details/CVAN_MI-364",
                        "source_video_url": "https://archive.org/download/CVAN_MI-364/MI-364.mp4",
                        "source_video_sha256": SOURCE_VIDEO_SHA256,
                        "license": "CC BY 3.0",
                        "image_sha256": image_hash,
                        "class_id": class_id,
                        "class_name": NAMES[class_id],
                        "x_center_norm": x_center,
                        "y_center_norm": y_center,
                        "width_norm": width,
                        "height_norm": height,
                        "area_percent": area_percent,
                        "scale_bin": (
                            "small_0.5_to_2pct"
                            if area_percent < 2
                            else "medium_2_to_8pct"
                            if area_percent < 8
                            else "large_8_to_20pct"
                            if area_percent < 20
                            else "xlarge_ge_20pct"
                        ),
                        "semantic_note": note,
                        "manual_box": True,
                        "temporal_reviewed": True,
                        "eligible_for_clean_train": True,
                    }
                )
            image.save(overlays / image_name, quality=96)
        (labels_out / f"{Path(image_name).stem}.txt").write_text(
            "\n".join(yolo_lines) + "\n", encoding="utf-8"
        )

    selected_paths = [images_out / name for name in SELECTION]
    near_pairs: list[dict[str, object]] = []
    for index, left in enumerate(selected_paths):
        for right in selected_paths[index + 1 :]:
            distance = (dhash(left) ^ dhash(right)).bit_count()
            near_pairs.append(
                {"left": left.name, "right": right.name, "dhash_distance": distance}
            )

    with (REPORT / "source_and_label_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "CVAN_MI364_REVIEWED_TRAIN_CANDIDATES_STAGED_NOT_MERGED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "images": len(SELECTION),
        "labels": sum(label_counts.values()),
        "class_counts": {str(key): value for key, value in label_counts.items()},
        "passive_scale_bins": {
            name: sum(row["class_id"] == 1 and row["scale_bin"] == name for row in rows)
            for name in ("small_0.5_to_2pct", "medium_2_to_8pct", "large_8_to_20pct", "xlarge_ge_20pct")
        },
        "independent_events": 1,
        "temporal_spacing_seconds": [40.0, 6.0],
        "within_pack_dhash_pairs": near_pairs,
        "reference_train_images_hashed": len(reference_hashes),
        "exact_reference_train_collisions": 0,
        "manual_boxes": True,
        "automatic_labels": False,
        "overlay_qa_required_before_merge": True,
        "training_data_modified": False,
        "protected_splits_accessed": False,
        "limitation": "single 1989 simulated event with distinctive thermal/flotation clothing; count as one source event, not three independent scenes",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
