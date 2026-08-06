"""Render CSV image pairs as side-by-side contact sheets for manual review."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--left-column", default="left_image")
    parser.add_argument("--right-column", default="right_image")
    parser.add_argument("--pairs-per-sheet", type=int, default=8)
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default()
    cell_width, image_height, caption_height = 480, 270, 48
    row_height = image_height + caption_height

    for sheet_index in range(0, len(rows), args.pairs_per_sheet):
        chunk = rows[sheet_index : sheet_index + args.pairs_per_sheet]
        canvas = Image.new(
            "RGB",
            (cell_width * 2, row_height * len(chunk)),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        for row_offset, row in enumerate(chunk):
            for column_offset, key in enumerate(
                (args.left_column, args.right_column)
            ):
                path = Path(row[key])
                if not path.is_absolute() and args.root is not None:
                    path = args.root / path
                with Image.open(path) as source:
                    image = ImageOps.contain(
                        source.convert("RGB"),
                        (cell_width, image_height),
                        Image.Resampling.LANCZOS,
                    )
                x = column_offset * cell_width + (cell_width - image.width) // 2
                y = row_offset * row_height + (image_height - image.height) // 2
                canvas.paste(image, (x, y))
                caption = (
                    f"{sheet_index + row_offset + 1:03d} "
                    f"d={row.get('distance', '?')} {path.name}"
                )
                draw.text(
                    (column_offset * cell_width + 6, row_offset * row_height + image_height + 5),
                    caption[:78],
                    fill="black",
                    font=font,
                )
            draw.line(
                (0, (row_offset + 1) * row_height - 1, cell_width * 2, (row_offset + 1) * row_height - 1),
                fill="#bbbbbb",
            )
        sheet_number = sheet_index // args.pairs_per_sheet + 1
        canvas.save(args.output_dir / f"sheet_{sheet_number:03d}.jpg", quality=92)

    print(f"Rendered {len(rows)} pairs into {args.output_dir}")


if __name__ == "__main__":
    main()
