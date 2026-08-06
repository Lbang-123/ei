#!/usr/bin/env python3
"""Render exact-pixel coordinate grids for manual bounding-box keyframes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--grid", type=int, default=40)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--rows", type=int, default=2)
    return parser.parse_args()


def resolved(path: Path) -> Path:
    result = path if path.is_absolute() else ROOT / path
    result = result.resolve()
    result.relative_to(ROOT.resolve())
    return result


def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main() -> None:
    config = args()
    images_root = resolved(config.images_root)
    output = resolved(config.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    paths = [images_root / name for name in config.image]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    label_font = font(16)
    per_sheet = config.cols * config.rows
    for sheet_index in range(math.ceil(len(paths) / per_sheet)):
        subset = paths[sheet_index * per_sheet : (sheet_index + 1) * per_sheet]
        panels = []
        for path in subset:
            image = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(image)
            width, height = image.size
            for x in range(0, width, config.grid):
                draw.line((x, 0, x, height - 1), fill="#ffd60a", width=1)
                draw.text((x + 2, 2), str(x), fill="#ffd60a", font=label_font)
            for y in range(0, height, config.grid):
                draw.line((0, y, width - 1, y), fill="#64d2ff", width=1)
                draw.text((2, y + 2), str(y), fill="#64d2ff", font=label_font)
            panel = Image.new("RGB", (width, height + 26), "#15171b")
            panel.paste(image, (0, 26))
            ImageDraw.Draw(panel).text((4, 4), path.name, fill="white", font=label_font)
            panels.append(panel)
        panel_width = max(panel.width for panel in panels)
        panel_height = max(panel.height for panel in panels)
        sheet = Image.new(
            "RGB",
            (config.cols * panel_width, config.rows * panel_height),
            "#15171b",
        )
        for index, panel in enumerate(panels):
            sheet.paste(
                panel,
                ((index % config.cols) * panel_width, (index // config.cols) * panel_height),
            )
        sheet.save(output / f"sheet_{sheet_index + 1:03d}.jpg", quality=94)
    print(f"Created {len(paths)} keyframes across {math.ceil(len(paths) / per_sheet)} sheets")


if __name__ == "__main__":
    main()

