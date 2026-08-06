#!/usr/bin/env python3
"""Build a non-destructive image/label quality review queue for the drowning dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)
SOURCE_EXTENSION_RE = re.compile(r"_(?:jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)


def source_group_from_stem(stem: str) -> str:
    stem = ROBOFLOW_HASH_RE.sub("", stem)
    stem = SOURCE_EXTENSION_RE.sub("", stem)
    normalized = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    if normalized.startswith("yt_"):
        normalized = re.sub(r"_\d{3,6}$", "", normalized)
    return normalized or stem.lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "drowning_clean")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "source_metadata_template.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "data_quality_v2")
    parser.add_argument("--sheet-items", type=int, default=64)
    return parser.parse_args()


def read_image(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row.get("image_path", "").replace("\\", "/"): row for row in rows}


def read_labels(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    boxes = []
    errors = []
    if not path.is_file():
        return boxes, ["missing_label_file"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"bad_field_count_l{line_number}")
            continue
        try:
            class_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"non_numeric_label_l{line_number}")
            continue
        if class_id not in CLASS_NAMES:
            errors.append(f"bad_class_{class_id}_l{line_number}")
        if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
            errors.append(f"out_of_range_bbox_l{line_number}")
        if x - w / 2 < -1e-4 or y - h / 2 < -1e-4 or x + w / 2 > 1.0001 or y + h / 2 > 1.0001:
            errors.append(f"bbox_outside_image_l{line_number}")
        boxes.append((class_id, x, y, w, h))
    if not boxes:
        errors.append("empty_label")
    return boxes, errors


def analyze_image(image: np.ndarray) -> dict[str, float | int]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "width": width,
        "height": height,
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def score_row(metrics: dict[str, float | int], boxes, label_errors, metadata) -> tuple[int, list[str]]:
    flags = list(label_errors)
    priority = 10 * len(label_errors)
    min_side = min(int(metrics["width"]), int(metrics["height"]))
    if min_side < 320:
        flags.append("low_resolution")
        priority += 3
    if float(metrics["laplacian_var"]) < 35:
        flags.append("likely_blur")
        priority += 3
    if float(metrics["brightness"]) < 30:
        flags.append("very_dark")
        priority += 2
    if float(metrics["brightness"]) > 225:
        flags.append("very_bright")
        priority += 2
    if float(metrics["contrast"]) < 25:
        flags.append("low_contrast")
        priority += 2

    class_ids = {box[0] for box in boxes}
    areas = [box[3] * box[4] for box in boxes]
    if len(class_ids) > 1:
        flags.append("mixed_behavior_classes")
        priority += 3
    if any(area < 0.0025 for area in areas):
        flags.append("very_tiny_target")
        priority += 2
    if any(box[0] == 0 and box[3] * box[4] < 0.02 for box in boxes):
        flags.append("small_active_drowning_priority")
        priority += 4
    for _, x, y, w, h in boxes:
        if min(x - w / 2, y - h / 2, 1 - (x + w / 2), 1 - (y + h / 2)) < 0.002:
            flags.append("border_touching_box")
            priority += 1
            break

    verified = str(metadata.get("metadata_verified", "")).strip().lower() == "true"
    license_text = str(metadata.get("license_or_permission", "")).strip()
    source_url = str(metadata.get("source_url", "")).strip()
    if not verified or not license_text or not source_url:
        flags.append("source_metadata_incomplete")
        priority += 2
    return priority, sorted(set(flags))


def draw_thumbnail(row: dict[str, object], tile_width: int = 240, tile_height: int = 190) -> Image.Image:
    path = Path(str(row["absolute_image_path"]))
    image = Image.open(path).convert("RGB")
    original_width, original_height = image.size
    canvas = Image.new("RGB", (tile_width, tile_height), "white")
    image.thumbnail((tile_width, tile_height - 42), Image.Resampling.LANCZOS)
    x0 = (tile_width - image.width) // 2
    y0 = 0
    canvas.paste(image, (x0, y0))
    draw = ImageDraw.Draw(canvas)
    for box in row["boxes"]:
        class_id, x, y, w, h = box
        left = x0 + (x - w / 2) * image.width
        top = y0 + (y - h / 2) * image.height
        right = x0 + (x + w / 2) * image.width
        bottom = y0 + (y + h / 2) * image.height
        color = {0: "#e53935", 1: "#fb8c00", 2: "#1e88e5"}.get(class_id, "#8e24aa")
        draw.rectangle((left, top, right, bottom), outline=color, width=2)
    label = f"P{row['review_priority']} {row['split']} {Path(str(row['image_path'])).name[:24]}"
    flags = str(row["quality_flags"]).replace(";", ", ")[:55]
    draw.rectangle((0, tile_height - 42, tile_width, tile_height), fill="white")
    draw.text((4, tile_height - 40), label, fill="black", font=ImageFont.load_default())
    draw.text((4, tile_height - 24), flags, fill="#8b0000", font=ImageFont.load_default())
    return canvas


def make_contact_sheet(rows: list[dict[str, object]], path: Path, limit: int) -> None:
    selected = rows[:limit]
    if not selected:
        return
    columns = 4
    tile_width, tile_height = 240, 190
    sheet = Image.new("RGB", (columns * tile_width, ((len(selected) + columns - 1) // columns) * tile_height), "white")
    for index, row in enumerate(selected):
        tile = draw_thumbnail(row, tile_width, tile_height)
        sheet.paste(tile, ((index % columns) * tile_width, (index // columns) * tile_height))
    sheet.save(path, quality=92)


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_by_path = load_metadata(args.metadata.resolve())
    rows: list[dict[str, object]] = []

    for split in ("train", "val", "test"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
            relative = image_path.relative_to(dataset).as_posix()
            image = read_image(image_path)
            label_path = label_dir / f"{image_path.stem}.txt"
            boxes, label_errors = read_labels(label_path)
            if image is None:
                metrics = {"width": 0, "height": 0, "brightness": 0.0, "contrast": 0.0, "laplacian_var": 0.0}
                label_errors.append("unreadable_image")
            else:
                metrics = analyze_image(image)
            metadata = metadata_by_path.get(relative, {})
            priority, flags = score_row(metrics, boxes, label_errors, metadata)
            class_counts = Counter(box[0] for box in boxes)
            row: dict[str, object] = {
                "review_priority": priority,
                "split": split,
                "image_path": relative,
                "label_path": label_path.relative_to(dataset).as_posix() if label_path.exists() else "",
                "sha256": sha256(image_path),
                "source_group": source_group_from_stem(image_path.stem),
                "source_group_size": 0,
                **metrics,
                "label_count": len(boxes),
                "active_drowning": class_counts[0],
                "passive_drowning": class_counts[1],
                "swimming": class_counts[2],
                "min_bbox_area": min((box[3] * box[4] for box in boxes), default=0.0),
                "quality_flags": ";".join(flags),
                "source_url": metadata.get("source_url", ""),
                "license_or_permission": metadata.get("license_or_permission", ""),
                "metadata_verified": metadata.get("metadata_verified", "false"),
                "manual_label_status": "",
                "manual_keep_status": "",
                "reviewer_notes": "",
                "absolute_image_path": str(image_path),
                "boxes": boxes,
            }
            rows.append(row)

    split_group_counts = Counter((str(row["split"]), str(row["source_group"])) for row in rows)
    for row in rows:
        group_size = split_group_counts[(str(row["split"]), str(row["source_group"]))]
        row["source_group_size"] = group_size
        if group_size >= 10:
            flags = [flag for flag in str(row["quality_flags"]).split(";") if flag]
            flags.append("overrepresented_source_group")
            row["quality_flags"] = ";".join(sorted(set(flags)))
            row["review_priority"] = int(row["review_priority"]) + 3

    rows.sort(key=lambda row: (-int(row["review_priority"]), str(row["split"]), str(row["image_path"])))
    export_fields = [key for key in rows[0] if key not in {"absolute_image_path", "boxes"}]
    with (output / "quality_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=export_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in export_fields} for row in rows)

    flagged = [row for row in rows if int(row["review_priority"]) > 0]
    active_priority = [row for row in rows if int(row["active_drowning"]) and "small_active_drowning_priority" in str(row["quality_flags"])]
    make_contact_sheet(flagged, output / "highest_priority_review.jpg", args.sheet_items)
    make_contact_sheet(active_priority, output / "small_active_drowning_review.jpg", args.sheet_items)

    flag_counts = Counter(flag for row in rows for flag in str(row["quality_flags"]).split(";") if flag)
    summary = {
        "dataset": str(dataset),
        "images": len(rows),
        "priority_ge_10": sum(int(row["review_priority"]) >= 10 for row in rows),
        "priority_ge_5": sum(int(row["review_priority"]) >= 5 for row in rows),
        "small_active_drowning_priority": len(active_priority),
        "flag_counts": dict(flag_counts.most_common()),
        "outputs": {
            "queue": "quality_review_queue.csv",
            "highest_priority_sheet": "highest_priority_review.jpg",
            "small_active_sheet": "small_active_drowning_review.jpg",
        },
        "note": "The queue is non-destructive. No image or label was modified or deleted.",
    }
    (output / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
