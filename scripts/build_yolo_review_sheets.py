#!/usr/bin/env python3
"""Create deterministic contact sheets from images and optional YOLO labels."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COLORS = ("#ff453a", "#ffd60a", "#32d74b", "#64d2ff", "#bf5af2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--require-class", type=int)
    parser.add_argument("--classes", default="active_drowning,passive_drowning,swimming")
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--panel-width", type=int, default=300)
    parser.add_argument("--panel-height", type=int, default=260)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    resolved = candidate.resolve()
    resolved.relative_to(ROOT.resolve())
    return resolved


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def read_boxes(
    label_path: Path | None,
    width: int,
    height: int,
) -> list[tuple[int, float, float, float, float, float | None]]:
    if label_path is None or not label_path.is_file():
        return []
    result = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        cls = int(fields[0])
        xc, yc, bw, bh = (float(value) for value in fields[1:5])
        confidence = float(fields[5]) if len(fields) > 5 else None
        result.append(
            (
                cls,
                (xc - bw / 2) * width,
                (yc - bh / 2) * height,
                (xc + bw / 2) * width,
                (yc + bh / 2) * height,
                confidence,
            )
        )
    return result


def main() -> None:
    args = parse_args()
    if args.cols <= 0 or args.rows <= 0:
        raise ValueError("grid dimensions must be positive")
    images_root = resolve(args.images)
    labels_root = resolve(args.labels) if args.labels else None
    output = resolve(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    class_names = [value.strip() for value in args.classes.split(",")]
    paths = sorted(
        path
        for path in images_root.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.name.startswith(args.prefix)
    )
    if args.require_class is not None:
        if labels_root is None:
            raise ValueError("--require-class requires --labels")
        paths = [
            path
            for path in paths
            if any(
                line.split() and int(line.split()[0]) == args.require_class
                for line in (labels_root / f"{path.stem}.txt")
                .read_text(encoding="utf-8-sig")
                .splitlines()
            )
        ]
    if not paths:
        raise ValueError("no matching images")

    font = load_font(15)
    small = load_font(12)
    per_sheet = args.cols * args.rows
    index_rows = []
    for number, path in enumerate(paths, start=1):
        index_rows.append(
            {
                "review_id": f"Y{number:04d}",
                "sheet": f"sheet_{(number - 1) // per_sheet + 1:03d}.jpg",
                "file_name": path.name,
                "image_path": path.relative_to(ROOT).as_posix(),
                "label_path": (
                    (labels_root / f"{path.stem}.txt").relative_to(ROOT).as_posix()
                    if labels_root
                    else ""
                ),
            }
        )

    for sheet_index in range(math.ceil(len(paths) / per_sheet)):
        canvas = Image.new(
            "RGB",
            (args.cols * args.panel_width, args.rows * args.panel_height),
            "#15171b",
        )
        draw = ImageDraw.Draw(canvas)
        subset = paths[sheet_index * per_sheet : (sheet_index + 1) * per_sheet]
        for slot, path in enumerate(subset):
            row, col = divmod(slot, args.cols)
            x0, y0 = col * args.panel_width, row * args.panel_height
            image = Image.open(path).convert("RGB")
            overlay = ImageDraw.Draw(image)
            label_path = labels_root / f"{path.stem}.txt" if labels_root else None
            classes = []
            for cls, left, top, right, bottom, confidence in read_boxes(
                label_path, image.width, image.height
            ):
                color = COLORS[cls % len(COLORS)]
                name = class_names[cls] if cls < len(class_names) else str(cls)
                text = name if confidence is None else f"{name} {confidence:.2f}"
                overlay.rectangle(
                    (left, top, right, bottom),
                    outline=color,
                    width=max(2, image.width // 320),
                )
                overlay.text((left + 2, max(0, top - 15)), text, fill=color, font=small)
                classes.append(name)
            fitted = ImageOps.contain(
                image,
                (args.panel_width - 8, args.panel_height - 48),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(
                fitted,
                (
                    x0 + (args.panel_width - fitted.width) // 2,
                    y0 + 44 + (args.panel_height - 46 - fitted.height) // 2,
                ),
            )
            number = sheet_index * per_sheet + slot + 1
            draw.text((x0 + 6, y0 + 4), f"Y{number:04d} {path.name}", fill="white", font=font)
            draw.text(
                (x0 + 6, y0 + 23),
                "|".join(sorted(set(classes))) or "no detection",
                fill="#c7ccd4",
                font=small,
            )
            draw.rectangle(
                (x0, y0, x0 + args.panel_width - 1, y0 + args.panel_height - 1),
                outline="#4a4f59",
            )
        canvas.save(output / f"sheet_{sheet_index + 1:03d}.jpg", quality=92, subsampling=0)

    with (output / "review_index.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"Created {len(paths)} review entries across {math.ceil(len(paths) / per_sheet)} sheets")


if __name__ == "__main__":
    main()
