"""Render the largest target-containing duplicate clusters for visual review."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-prefix", default="wang2628_")
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--max-members", type=int, default=20)
    args = parser.parse_args()

    with args.clusters.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if int(row["target_images"]) > 0
        ]
    rows.sort(key=lambda row: int(row["target_images"]), reverse=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default()
    cell_w, cell_h, caption_h = 300, 180, 30
    columns = 4
    for cluster_index, row in enumerate(rows[: args.top], start=1):
        members = [Path(value) for value in row["members"].split("|") if value]
        members.sort(
            key=lambda path: (
                not path.name.startswith(args.target_prefix),
                path.name,
            )
        )
        shown = members[: args.max_members]
        row_count = (len(shown) + columns - 1) // columns
        header_h = 46
        canvas = Image.new(
            "RGB",
            (columns * cell_w, header_h + row_count * (cell_h + caption_h)),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (8, 8),
            (
                f"cluster={cluster_index} size={row['cluster_size']} "
                f"base={row['base_images']} target={row['target_images']} "
                f"shown={len(shown)}"
            ),
            fill="black",
            font=font,
        )
        for index, path in enumerate(shown):
            grid_y, grid_x = divmod(index, columns)
            with Image.open(path) as source:
                image = ImageOps.contain(
                    source.convert("RGB"),
                    (cell_w, cell_h),
                    Image.Resampling.LANCZOS,
                )
            x = grid_x * cell_w + (cell_w - image.width) // 2
            y = header_h + grid_y * (cell_h + caption_h)
            canvas.paste(image, (x, y))
            draw.text(
                (grid_x * cell_w + 5, y + cell_h + 4),
                path.name[:44],
                fill="black",
                font=font,
            )
        canvas.save(
            args.output_dir / f"target_cluster_{cluster_index:02d}.jpg",
            quality=92,
        )

    print(f"Rendered {min(args.top, len(rows))} target-containing clusters.")


if __name__ == "__main__":
    main()
