#!/usr/bin/env python3
"""Build full-frame plus crop contact sheets for selected unresolved samples."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "drowning_2k_curated"
MANIFEST = DATASET / "curation_manifest.csv"
OUTPUT = ROOT / "reports" / "drowning_2k_unresolved_review"
COLS, ROWS = 4, 4
PANEL_W, PANEL_H = 400, 500
HEADER_H, FULL_H, CROP_H = 44, 276, 180


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.contain(image, size, Image.Resampling.LANCZOS)


def paste_center(canvas: Image.Image, image: Image.Image, box: tuple[int, int, int, int]) -> None:
    left, top, right, bottom = box
    x = left + (right - left - image.width) // 2
    y = top + (bottom - top - image.height) // 2
    canvas.paste(image, (x, y))


def read_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, xc, yc, bw, bh = line.split()[:5]
        boxes.append((int(cls), float(xc) * width, float(yc) * height, float(bw) * width, float(bh) * height))
    return boxes


def expanded_crop(image: Image.Image, box: tuple[int, float, float, float, float]) -> Image.Image:
    _, xc, yc, bw, bh = box
    side_w = max(bw * 2.2, image.width * 0.22)
    side_h = max(bh * 2.2, image.height * 0.22)
    left = max(0, int(xc - side_w / 2))
    top = max(0, int(yc - side_h / 2))
    right = min(image.width, int(xc + side_w / 2))
    bottom = min(image.height, int(yc + side_h / 2))
    return image.crop((left, top, right, bottom))


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["selection_tier"] == "unresolved"]
    rows.sort(key=lambda row: (row["assigned_class"], row["source_group"], row["original_image"]))
    font = ImageFont.truetype("arial.ttf", 18)
    small = ImageFont.truetype("arial.ttf", 14)
    index_rows = []
    for number, row in enumerate(rows, start=1):
        row["review_id"] = f"U{number:03d}"
        row["sheet"] = f"unresolved_{(number - 1) // (COLS * ROWS) + 1:02d}.jpg"
        index_rows.append(row)

    for sheet_index in range((len(rows) + COLS * ROWS - 1) // (COLS * ROWS)):
        canvas = Image.new("RGB", (COLS * PANEL_W, ROWS * PANEL_H), "#17191d")
        draw = ImageDraw.Draw(canvas)
        batch = index_rows[sheet_index * COLS * ROWS : (sheet_index + 1) * COLS * ROWS]
        for slot, row in enumerate(batch):
            col, grid_row = slot % COLS, slot // COLS
            x0, y0 = col * PANEL_W, grid_row * PANEL_H
            image_path = DATASET / row["image"]
            label_path = DATASET / row["label"]
            image = Image.open(image_path).convert("RGB")
            boxes = read_boxes(label_path, image.width, image.height)
            annotated = image.copy()
            adraw = ImageDraw.Draw(annotated)
            assigned_id = 0 if row["assigned_class"] == "active_drowning" else 1
            for cls, xc, yc, bw, bh in boxes:
                left, top, right, bottom = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
                color = "#ff3b30" if cls == assigned_id else "#36c5f0"
                adraw.rectangle((left, top, right, bottom), outline=color, width=max(2, image.width // 400))
            full = fit(annotated, (PANEL_W - 10, FULL_H - 8))
            paste_center(canvas, full, (x0 + 5, y0 + HEADER_H, x0 + PANEL_W - 5, y0 + HEADER_H + FULL_H))
            assigned_boxes = [box for box in boxes if box[0] == assigned_id]
            if assigned_boxes:
                largest = max(assigned_boxes, key=lambda box: box[3] * box[4])
                crop = fit(expanded_crop(image, largest), (PANEL_W - 10, CROP_H - 8))
                paste_center(canvas, crop, (x0 + 5, y0 + HEADER_H + FULL_H, x0 + PANEL_W - 5, y0 + PANEL_H - 4))
            short_class = "ACTIVE" if assigned_id == 0 else "PASSIVE"
            draw.text((x0 + 8, y0 + 4), f"{row['review_id']}  {short_class}", fill="white", font=font)
            group_text = f"group: {row['source_group'][:34]}"
            draw.text((x0 + 8, y0 + 25), group_text, fill="#c7ccd4", font=small)
            draw.rectangle((x0, y0, x0 + PANEL_W - 1, y0 + PANEL_H - 1), outline="#555b66", width=1)
        canvas.save(OUTPUT / f"unresolved_{sheet_index + 1:02d}.jpg", quality=92, subsampling=0)

    fields = list(index_rows[0]) + ["review_decision", "review_note"]
    with (OUTPUT / "review_index.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in index_rows:
            writer.writerow({**row, "review_decision": "", "review_note": ""})
    print(f"Created {len(index_rows)} review entries in {OUTPUT}")


if __name__ == "__main__":
    main()
