#!/usr/bin/env python3
"""Build labelled contact sheets for the round-4 DVIDS visual review."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round4" / "source_manifest.csv"
OUTPUT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round4" / "contact_sheets"

GROUPS = {
    "dive_medicine_2019": lambda value: 5_554_000 <= value < 5_561_100,
    "camp_schwab_2024": lambda value: 8_371_000 <= value < 8_372_000,
    "onslow_beach_2024": lambda value: 8_438_000 <= value < 8_439_000,
    "fdcc_djibouti_2025": lambda value: 8_882_000 <= value < 8_883_000,
    "mcwss_2025": lambda value: 9_140_000 <= value < 9_141_000,
}


def main() -> int:
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    cols, rows_per_sheet = 4, 5
    tile_w, image_h, label_h = 320, 220, 34
    for group_name, selector in GROUPS.items():
        selected = [row for row in rows if selector(int(row["photo_id"]))]
        for page_index in range(0, len(selected), cols * rows_per_sheet):
            page = selected[page_index : page_index + cols * rows_per_sheet]
            sheet = Image.new("RGB", (cols * tile_w, rows_per_sheet * (image_h + label_h)), "white")
            draw = ImageDraw.Draw(sheet)
            for index, row in enumerate(page):
                source = ROOT / row["local_image"]
                with Image.open(source) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    thumb = ImageOps.contain(image, (tile_w - 8, image_h - 8))
                x = (index % cols) * tile_w
                y = (index // cols) * (image_h + label_h)
                image_x = x + (tile_w - thumb.width) // 2
                image_y = y + (image_h - thumb.height) // 2
                sheet.paste(thumb, (image_x, image_y))
                draw.rectangle((x, y, x + tile_w - 1, y + image_h + label_h - 1), outline="black", width=1)
                draw.text((x + 6, y + image_h + 5), row["photo_id"], fill="black", font=font)
            output = OUTPUT / f"{group_name}_{page_index // (cols * rows_per_sheet) + 1:02d}.jpg"
            sheet.save(output, quality=92)
            print(output.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
