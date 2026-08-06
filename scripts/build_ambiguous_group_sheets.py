#!/usr/bin/env python3
"""Create one boxed representative per ambiguous external source group."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "datasets" / "staging" / "mibugi_v6_2000" / "staging_manifest.csv",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "mibugi_group_review")
    parser.add_argument("--items-per-sheet", type=int, default=64)
    return parser.parse_args()


def source_group(original_image: str) -> str:
    stem = ROBOFLOW_HASH_RE.sub("", Path(original_image).stem)
    stem = re.sub(r"_(?:jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)
    group = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    group = re.sub(r"((?:_mp4|_mov))_\d{1,6}$", r"\1", group)
    group = re.sub(r"(_wa)\d{3,6}$", r"\1", group)
    group = re.sub(r"(_\d{6})_\d{1,3}$", r"\1", group)
    session_patterns = (
        (r"^img_(\d{8}).*$", r"img_\1"),
        (r"^output\d+(?:_\d+)?$", "output"),
        (r"^images_?\d+.*$", "images"),
        (r"^screenshot_(\d{4}_\d{2}_\d{2}).*$", r"screenshot_\1"),
        (r"^screenshot_?\d+.*$", "screenshot"),
        (r"^qq_.*$", "qq"),
        (r"^youtube_?\d+.*$", "youtube"),
        (r"^whatsapp_video_(\d{4}_\d{2}_\d{2})_at_(\d{1,2})_(\d{2}).*$", r"whatsapp_video_\1_at_\2_\3"),
        (r"^video_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}).*$", r"video_\1"),
    )
    for pattern, replacement in session_patterns:
        if re.match(pattern, group):
            group = re.sub(pattern, replacement, group)
            break
    return group or Path(original_image).stem.lower()


def drowning_boxes(label_path: Path) -> list[tuple[float, float, float, float]]:
    boxes = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) == 0:
            boxes.append(tuple(map(float, parts[1:])))
    return boxes


def representative_score(row: dict[str, str]) -> tuple[float, int]:
    boxes = drowning_boxes(Path(row["staged_label"]))
    largest = max((width * height for _, _, width, height in boxes), default=0.0)
    single_class_bonus = int(row["source_classes"] == "Drowning")
    return largest, single_class_bonus


def draw_sheet(rows: list[dict[str, str]], output: Path) -> None:
    columns, tile_width, image_height, caption_height = 8, 240, 180, 40
    row_count = (len(rows) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_width, row_count * (image_height + caption_height)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        left = (index % columns) * tile_width
        top = (index // columns) * (image_height + caption_height)
        with Image.open(row["staged_image"]) as source:
            source = source.convert("RGB")
            original_width, original_height = source.size
            source.thumbnail((tile_width, image_height))
            offset_x = left + (tile_width - source.width) // 2
            offset_y = top + (image_height - source.height) // 2
            canvas.paste(source, (offset_x, offset_y))
            for x, y, width, height in drowning_boxes(Path(row["staged_label"])):
                x1 = offset_x + (x - width / 2) * source.width
                y1 = offset_y + (y - height / 2) * source.height
                x2 = offset_x + (x + width / 2) * source.width
                y2 = offset_y + (y + height / 2) * source.height
                draw.rectangle((x1, y1, x2, y2), outline="#ff3030", width=2)
        draw.text((left + 3, top + image_height + 3), row["group_id"], fill="black", font=font)
        draw.text((left + 3, top + image_height + 17), row["source_group"][:35], fill="black", font=font)
    canvas.save(output, quality=94)


def main() -> None:
    args = parse_args()
    with args.manifest.resolve().open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["status"] == "review" and row["reason"] == "ambiguous_source_class"
        ]
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[source_group(row["original_image"])].append(row)
    representatives = []
    for index, (group, group_rows) in enumerate(sorted(grouped.items()), 1):
        selected = max(group_rows, key=representative_score).copy()
        selected["group_id"] = f"G{index:04d}"
        selected["source_group"] = group
        selected["group_image_count"] = str(len(group_rows))
        selected["largest_drowning_box_area"] = f"{representative_score(selected)[0]:.6f}"
        selected["manual_decision"] = ""
        selected["reviewer_note"] = ""
        representatives.append(selected)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fields = [
        "group_id", "source_group", "group_image_count", "largest_drowning_box_area",
        "original_image", "staged_image", "staged_label", "source_classes",
        "manual_decision", "reviewer_note",
    ]
    with (output / "group_review_index.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(representatives)
    for start in range(0, len(representatives), args.items_per_sheet):
        sheet_number = start // args.items_per_sheet + 1
        draw_sheet(
            representatives[start: start + args.items_per_sheet],
            output / f"ambiguous_groups_{sheet_number:02d}.jpg",
        )
    print(f"groups={len(representatives)} sheets={(len(representatives) + args.items_per_sheet - 1) // args.items_per_sheet}")


if __name__ == "__main__":
    main()
