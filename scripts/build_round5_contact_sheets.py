#!/usr/bin/env python3
"""Build labelled contact sheets for the round-5 DVIDS visual review."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round5"
MANIFEST = REPORT / "source_manifest.csv"
OUTPUT = REPORT / "contact_sheets"


def group_name(photo_id: int) -> str:
    if 9_137_000 <= photo_id < 9_138_000:
        return "mciws_combat_center_2025_photographer2"
    if 9_490_000 <= photo_id < 9_500_000:
        return "quantico_wsa_2026"
    raise ValueError(f"unmapped photo id: {photo_id}")


def main() -> int:
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    # Overlapping gallery seeds can rediscover the seed page.  Review each
    # physical DVIDS item exactly once.
    unique = {int(row["photo_id"]): row for row in raw_rows}
    rows = [unique[key] for key in sorted(unique)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    cols, rows_per_sheet = 4, 5
    tile_w, image_h, label_h = 320, 220, 34
    for group in sorted({group_name(int(row["photo_id"])) for row in rows}):
        selected = [row for row in rows if group_name(int(row["photo_id"])) == group]
        for page_index in range(0, len(selected), cols * rows_per_sheet):
            page = selected[page_index : page_index + cols * rows_per_sheet]
            sheet = Image.new("RGB", (cols * tile_w, rows_per_sheet * (image_h + label_h)), "white")
            draw = ImageDraw.Draw(sheet)
            for index, row in enumerate(page):
                source = ROOT / row["local_image"]
                with Image.open(source) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
                    thumb = ImageOps.contain(image, (tile_w - 8, image_h - 8))
                x = (index % cols) * tile_w
                y = (index // cols) * (image_h + label_h)
                sheet.paste(thumb, (x + (tile_w - thumb.width) // 2, y + (image_h - thumb.height) // 2))
                draw.rectangle((x, y, x + tile_w - 1, y + image_h + label_h - 1), outline="black", width=1)
                draw.text((x + 6, y + image_h + 5), row["photo_id"], fill="black", font=font)
            output = OUTPUT / f"{group}_{page_index // (cols * rows_per_sheet) + 1:02d}.jpg"
            sheet.save(output, quality=92)
            print(output.relative_to(ROOT).as_posix())
    print(f"unique_review_items={len(rows)} raw_manifest_rows={len(raw_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
