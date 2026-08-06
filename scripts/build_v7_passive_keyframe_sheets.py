#!/usr/bin/env python3
"""Render passive video candidates with a normalized coordinate grid."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "data_expansion_v7_review" / "v7_object_annotation_staging_v1" / "staging_manifest.csv"
OUTPUT = ROOT / "reports" / "data_expansion_v7_review" / "v7_passive_keyframe_sheets"


def timestamp(row: dict[str, str]) -> float:
    try:
        return float(row["source_detail"].rsplit("@", 1)[1].removesuffix("s"))
    except (ValueError, IndexError):
        return 0.0


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["routing_class_id"] == "1" and row["source_id"].startswith("DOD_")
        ]
    for source_id in sorted({row["source_id"] for row in rows}):
        source_rows = sorted((row for row in rows if row["source_id"] == source_id), key=timestamp)
        cells: list[np.ndarray] = []
        for row in source_rows:
            image = cv2.imread(str(ROOT / row["staged_image"]))
            if image is None:
                raise OSError(row["staged_image"])
            scale = min(480 / image.shape[1], 270 / image.shape[0])
            image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
            canvas = np.full((310, 480, 3), 15, dtype=np.uint8)
            x0 = (480 - image.shape[1]) // 2
            y0 = 28 + (270 - image.shape[0]) // 2
            canvas[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]] = image
            for fraction in (0.25, 0.50, 0.75):
                x = x0 + round(image.shape[1] * fraction)
                y = y0 + round(image.shape[0] * fraction)
                cv2.line(canvas, (x, y0), (x, y0 + image.shape[0]), (230, 230, 230), 1)
                cv2.line(canvas, (x0, y), (x0 + image.shape[1], y), (230, 230, 230), 1)
            cv2.putText(
                canvas,
                f"{Path(row['staged_image']).stem} | {timestamp(row):.3f}s",
                (5, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cells.append(canvas)
        while len(cells) % 8:
            cells.append(np.full_like(cells[0], 15))
        for start in range(0, len(cells), 8):
            sheet = cv2.vconcat((cv2.hconcat(cells[start : start + 4]), cv2.hconcat(cells[start + 4 : start + 8])))
            path = OUTPUT / f"{source_id}_sheet_{start // 8 + 1:02d}.jpg"
            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93]):
                raise OSError(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
