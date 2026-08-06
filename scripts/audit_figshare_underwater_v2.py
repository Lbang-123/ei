#!/usr/bin/env python3
"""Audit the Figshare underwater drowning dataset without modifying source data."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def phash64(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8]
    median = float(np.median(low[1:, :]))
    bits = (low > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def read_record(image_path: Path, data_root: Path) -> dict:
    split = image_path.parent.name
    label_path = data_root / "labels" / split / f"{image_path.stem}.txt"
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"expected one annotation in {label_path}, found {len(lines)}")
    parts = lines[0].split()
    if len(parts) != 5:
        raise ValueError(f"malformed annotation in {label_path}")
    class_id = int(parts[0])
    bbox = [float(value) for value in parts[1:]]
    frame_id = int(image_path.stem.split("_")[-1])
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    return {
        "image": image_path.relative_to(data_root).as_posix(),
        "label": label_path.relative_to(data_root).as_posix(),
        "split": split,
        "frame_id": frame_id,
        "class_id": class_id,
        "bbox": bbox,
        "sha256": digest,
        "phash64": f"{phash64(image_path):016x}",
    }


def select_representatives(records: list[dict], limit: int = 96) -> list[dict]:
    ordered = sorted(records, key=lambda item: item["frame_id"])
    selected: list[dict] = []
    last_frame = None
    last_hash = None
    for record in ordered:
        current_hash = int(record["phash64"], 16)
        if last_frame is None or (
            record["frame_id"] - last_frame >= 24 and hamming(current_hash, last_hash) >= 8
        ):
            selected.append(record)
            last_frame = record["frame_id"]
            last_hash = current_hash
        if len(selected) >= limit:
            break
    return selected


def draw_contact_sheets(records: list[dict], data_root: Path, output_dir: Path, class_name: str) -> list[str]:
    sheet_paths: list[str] = []
    font = ImageFont.load_default()
    per_sheet, columns = 24, 6
    thumb_w, thumb_h, caption_h = 240, 135, 20
    for page_start in range(0, len(records), per_sheet):
        page = records[page_start : page_start + per_sheet]
        rows = (len(page) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + caption_h)), "white")
        for index, record in enumerate(page):
            image = Image.open(data_root / record["image"]).convert("RGB")
            x_center, y_center, width, height = record["bbox"]
            draw = ImageDraw.Draw(image)
            left = int((x_center - width / 2) * image.width)
            top = int((y_center - height / 2) * image.height)
            right = int((x_center + width / 2) * image.width)
            bottom = int((y_center + height / 2) * image.height)
            draw.rectangle((left, top, right, bottom), outline=(255, 40, 40), width=max(3, image.width // 400))
            image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            tile_x = (index % columns) * thumb_w
            tile_y = (index // columns) * (thumb_h + caption_h)
            sheet.paste(image, (tile_x + (thumb_w - image.width) // 2, tile_y))
            caption = f"{class_name} f{record['frame_id']:05d} {record['split']}"
            ImageDraw.Draw(sheet).text((tile_x + 4, tile_y + thumb_h + 3), caption, fill="black", font=font)
        page_number = page_start // per_sheet + 1
        path = output_dir / f"class_{records[0]['class_id']}_{class_name.lower()}_{page_number:02d}.jpg"
        sheet.save(path, quality=92)
        sheet_paths.append(str(path))
    return sheet_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = (data_root / "labels" / "train" / "classes.txt").read_text(encoding="utf-8").splitlines()
    image_paths = sorted((data_root / "images").glob("*/*.jpg"))
    records = [read_record(path, data_root) for path in image_paths]
    exact_unique = len({record["sha256"] for record in records})

    by_class = {class_id: [r for r in records if r["class_id"] == class_id] for class_id in range(len(class_names))}
    class_summary = {}
    representative_manifest = {}
    for class_id, class_name in enumerate(class_names):
        ordered = sorted(by_class[class_id], key=lambda item: item["frame_id"])
        adjacent_distances = [
            hamming(int(left["phash64"], 16), int(right["phash64"], 16))
            for left, right in zip(ordered, ordered[1:])
        ]
        representatives = select_representatives(ordered)
        representative_manifest[str(class_id)] = representatives
        class_summary[str(class_id)] = {
            "name": class_name,
            "images": len(ordered),
            "frame_min": min(r["frame_id"] for r in ordered),
            "frame_max": max(r["frame_id"] for r in ordered),
            "adjacent_phash_hamming_le_4": sum(distance <= 4 for distance in adjacent_distances),
            "adjacent_phash_hamming_median": float(np.median(adjacent_distances)),
            "representatives": len(representatives),
            "contact_sheets": draw_contact_sheets(representatives, data_root, output_dir, class_name),
        }

    report = {
        "data_root": str(data_root),
        "images": len(records),
        "exact_unique_images": exact_unique,
        "split_counts": dict(Counter(record["split"] for record in records)),
        "class_counts": dict(Counter(str(record["class_id"]) for record in records)),
        "class_summary": class_summary,
        "selection_rule": "frame gap >= 24 and pHash Hamming distance >= 8 from last selected; capped at 96/class",
        "warning": "Representatives are review candidates only; source class labels are not mapped to project labels.",
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "representative_manifest.json").write_text(
        json.dumps(representative_manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
