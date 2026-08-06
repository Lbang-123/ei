#!/usr/bin/env python3
"""Build deterministic annotated review sheets from a COCO detection dataset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


COLORS = ("#ff3b30", "#34c759", "#0a84ff", "#ff9f0a", "#bf5af2", "#64d2ff")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--include-csv", type=Path)
    parser.add_argument("--filename-column", default="file_name")
    parser.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="COLUMN=VALUE",
        help="Optional CSV equality filter; may be repeated.",
    )
    return parser.parse_args()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    value = 0
    for bit in (pixels[:, 1:] > pixels[:, :-1]).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def spread(rows: list[dict], count: int) -> list[dict]:
    if len(rows) <= count:
        return rows
    indices = [round(index * (len(rows) - 1) / (count - 1)) for index in range(count)]
    return [rows[index] for index in indices]


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    data = json.loads(args.annotations.resolve().read_text(encoding="utf-8"))
    categories = {item["id"]: item["name"] for item in data["categories"]}
    annotations: dict[int, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    files = {
        path.name: path
        for path in args.images_root.resolve().rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    }
    allowed_files: set[str] | None = None
    if args.include_csv:
        filters = []
        for expression in args.where:
            if "=" not in expression:
                raise ValueError(f"Invalid --where expression: {expression}")
            filters.append(tuple(expression.split("=", 1)))
        with args.include_csv.resolve().open(encoding="utf-8-sig", newline="") as handle:
            include_rows = list(csv.DictReader(handle))
        allowed_files = {
            Path(row[args.filename_column]).name
            for row in include_rows
            if all(row.get(column, "") == value for column, value in filters)
        }
    rows = []
    seen_hashes: set[int] = set()
    for item in sorted(data["images"], key=lambda row: row["file_name"].lower()):
        if allowed_files is not None and Path(item["file_name"]).name not in allowed_files:
            continue
        path = files.get(Path(item["file_name"]).name)
        if path is None:
            continue
        image_hash = dhash(path)
        if image_hash in seen_hashes:
            continue
        seen_hashes.add(image_hash)
        rows.append({"image": item, "path": path, "annotations": annotations[item["id"]]})
    selected = spread(rows, min(args.count, len(rows)))

    panel_w, panel_h = 400, 400
    per_sheet = args.cols * args.rows
    font = ImageFont.truetype("arial.ttf", 16)
    small = ImageFont.truetype("arial.ttf", 12)
    index_rows = []
    for number, row in enumerate(selected, start=1):
        sheet = f"sheet_{(number - 1) // per_sheet + 1:02d}.jpg"
        index_rows.append({
            "review_id": f"C{number:04d}",
            "sheet": sheet,
            "file_name": row["image"]["file_name"],
            "local_path": str(row["path"]),
            "classes": "|".join(sorted({categories[a["category_id"]] for a in row["annotations"]})),
        })
    for sheet_index in range((len(selected) + per_sheet - 1) // per_sheet):
        canvas = Image.new("RGB", (args.cols * panel_w, args.rows * panel_h), "#17191d")
        draw = ImageDraw.Draw(canvas)
        for slot, row in enumerate(selected[sheet_index * per_sheet : (sheet_index + 1) * per_sheet]):
            number = sheet_index * per_sheet + slot + 1
            col, grid_row = slot % args.cols, slot // args.cols
            x0, y0 = col * panel_w, grid_row * panel_h
            image = Image.open(row["path"]).convert("RGB")
            overlay = ImageDraw.Draw(image)
            for annotation in row["annotations"]:
                x, y, width, height = (float(value) for value in annotation["bbox"])
                category_id = annotation["category_id"]
                color = COLORS[category_id % len(COLORS)]
                overlay.rectangle((x, y, x + width, y + height), outline=color, width=max(2, image.width // 320))
                overlay.text((x + 2, max(0, y - 16)), categories[category_id], fill=color, font=small)
            fitted = ImageOps.contain(image, (panel_w - 8, panel_h - 58), Image.Resampling.LANCZOS)
            canvas.paste(fitted, (x0 + (panel_w - fitted.width) // 2, y0 + 52 + (panel_h - 55 - fitted.height) // 2))
            draw.text((x0 + 7, y0 + 4), f"C{number:04d}", fill="white", font=font)
            draw.text((x0 + 7, y0 + 25), Path(row["image"]["file_name"]).name[:52], fill="#c7ccd4", font=small)
            draw.rectangle((x0, y0, x0 + panel_w - 1, y0 + panel_h - 1), outline="#555b66")
        canvas.save(output / f"sheet_{sheet_index + 1:02d}.jpg", quality=90, subsampling=0)
    with (output / "review_index.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    (output / "summary.json").write_text(json.dumps({
        "images_in_coco": len(data["images"]),
        "dhash_unique": len(rows),
        "sampled": len(selected),
        "categories": categories,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(selected)} review entries from {len(rows)} dHash-unique images")


if __name__ == "__main__":
    main()
