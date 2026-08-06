#!/usr/bin/env python3
"""Create visual review sheets for the sampled Wang et al. drowning images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets" / "_sources" / "wang_kaikai_subset_220"
DEFAULT_OUTPUT = ROOT / "reports" / "wang_kaikai_subset_review_v1"
COLS, ROWS, PANEL_W, PANEL_H = 4, 4, 400, 400


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def boxes(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    result = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, xc, yc, bw, bh = line.split()[:5]
        if int(cls) != 2:
            continue
        result.append((float(xc) * width, float(yc) * height, float(bw) * width, float(bh) * height))
    return result


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    with (source / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: row["source_image"])
    font = ImageFont.truetype("arial.ttf", 18)
    small = ImageFont.truetype("arial.ttf", 14)
    index_rows = []
    for number, row in enumerate(rows, start=1):
        row["review_id"] = f"W{number:03d}"
        row["sheet"] = f"wang_{(number - 1) // 16 + 1:02d}.jpg"
        index_rows.append(row)
    for sheet_index in range((len(rows) + 15) // 16):
        canvas = Image.new("RGB", (COLS * PANEL_W, ROWS * PANEL_H), "#17191d")
        draw = ImageDraw.Draw(canvas)
        for slot, row in enumerate(index_rows[sheet_index * 16 : (sheet_index + 1) * 16]):
            col, grid_row = slot % COLS, slot // COLS
            x0, y0 = col * PANEL_W, grid_row * PANEL_H
            image = Image.open(row["local_image"]).convert("RGB")
            id_boxes = boxes(Path(row["local_label"]), image.width, image.height)
            adraw = ImageDraw.Draw(image)
            for xc, yc, bw, bh in id_boxes:
                adraw.rectangle((xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2), outline="#ff3b30", width=max(3, image.width // 400))
            fitted = ImageOps.contain(image, (PANEL_W - 10, PANEL_H - 55), Image.Resampling.LANCZOS)
            px = x0 + (PANEL_W - fitted.width) // 2
            py = y0 + 48 + (PANEL_H - 52 - fitted.height) // 2
            canvas.paste(fitted, (px, py))
            draw.text((x0 + 8, y0 + 5), row["review_id"], fill="white", font=font)
            draw.text((x0 + 8, y0 + 27), Path(row["source_image"]).name, fill="#c7ccd4", font=small)
            draw.rectangle((x0, y0, x0 + PANEL_W - 1, y0 + PANEL_H - 1), outline="#555b66")
        canvas.save(output / f"wang_{sheet_index + 1:02d}.jpg", quality=92, subsampling=0)
    fields = list(index_rows[0]) + ["manual_class", "review_decision", "review_note"]
    with (output / "review_index.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in index_rows:
            writer.writerow({**row, "manual_class": "", "review_decision": "", "review_note": ""})
    print(f"Created {len(rows)} review entries in {output}")


if __name__ == "__main__":
    main()
