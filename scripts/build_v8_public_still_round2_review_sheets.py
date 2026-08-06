#!/usr/bin/env python3
"""Build unlabelled contact sheets for manual review of round-2 public stills."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_still_candidates_round2"
    / "source_manifest.csv"
)
OUT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_still_candidates_round2"
    / "review_sheets"
)


def fit(image: Image.Image, width: int, height: int) -> Image.Image:
    result = image.copy()
    result.thumbnail((width, height), Image.Resampling.LANCZOS)
    return result


def main() -> None:
    if OUT.exists():
        raise RuntimeError(f"Refusing to overwrite review sheets: {OUT}")
    OUT.mkdir(parents=True)
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 25:
        raise RuntimeError(f"Expected 25 candidates, found {len(rows)}")
    if any(row["status"] != "downloaded_unlabeled_review_candidate" for row in rows):
        raise RuntimeError("Round-2 manifest contains an unsuccessful candidate")

    cols, rows_per_sheet = 4, 3
    cell_w, cell_h, header_h = 480, 360, 46
    per_sheet = cols * rows_per_sheet
    font = ImageFont.load_default()
    index_rows: list[dict[str, object]] = []
    for sheet_no, start in enumerate(range(0, len(rows), per_sheet), start=1):
        sheet = Image.new(
            "RGB", (cols * cell_w, rows_per_sheet * cell_h), (22, 22, 22)
        )
        sheet_name = f"round2_review_sheet_{sheet_no:02d}.jpg"
        for local_index, row in enumerate(rows[start : start + per_sheet]):
            global_index = start + local_index
            rr, cc = divmod(local_index, cols)
            x0, y0 = cc * cell_w, rr * cell_h
            source = ROOT / row["local_image"]
            with Image.open(source) as opened:
                image = fit(opened.convert("RGB"), cell_w - 12, cell_h - header_h - 12)
            px = x0 + (cell_w - image.width) // 2
            py = y0 + header_h + (cell_h - header_h - image.height) // 2
            sheet.paste(image, (px, py))
            draw = ImageDraw.Draw(sheet)
            label = f"R2-{global_index + 1:02d} | DVIDS {row['source_id']}"
            draw.text((x0 + 8, y0 + 7), label, fill=(255, 255, 255), font=font)
            decision_hint = row["caption"].replace("\n", " ")[:64]
            draw.text((x0 + 8, y0 + 25), decision_hint, fill=(190, 190, 190), font=font)
            index_rows.append(
                {
                    "review_id": f"R2-{global_index + 1:02d}",
                    "sheet": sheet_name,
                    "cell_row": rr + 1,
                    "cell_col": cc + 1,
                    "source_id": row["source_id"],
                    "local_image": row["local_image"],
                    "page_url": row["page_url"],
                    "caption": row["caption"],
                }
            )
        sheet.save(OUT / sheet_name, quality=93, subsampling=0)

    with (OUT / "review_index.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0].keys()))
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"wrote {len(list(OUT.glob('*.jpg')))} sheets for {len(rows)} candidates")


if __name__ == "__main__":
    main()
