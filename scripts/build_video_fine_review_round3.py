#!/usr/bin/env python3
"""Build 0.5-second review sheets around plausible passive-victim sequences."""

from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round3" / "videos" / "DOD_103167486.mp4"
OUTPUT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round3" / "fine_review"
WINDOWS = ((108.0, 122.0), (174.0, 195.0), (208.0, 232.0), (232.0, 248.0))
STEP = 0.5


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise OSError(VIDEO)
    font = ImageFont.load_default(size=17)
    cols, rows = 5, 5
    tile_w, tile_h, label_h = 320, 180, 30
    for window_index, (start, end) in enumerate(WINDOWS, 1):
        samples: list[tuple[float, Image.Image]] = []
        timestamp = start
        while timestamp <= end + 1e-9:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                samples.append((timestamp, image.copy()))
            timestamp += STEP
        per_sheet = cols * rows
        for start_index in range(0, len(samples), per_sheet):
            page = samples[start_index : start_index + per_sheet]
            sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (timestamp, image) in enumerate(page):
                x = (index % cols) * tile_w
                y = (index // cols) * (tile_h + label_h)
                sheet.paste(image, (x + (tile_w - image.width) // 2, y + (tile_h - image.height) // 2))
                draw.rectangle((x, y, x + tile_w - 1, y + tile_h + label_h - 1), outline="black")
                draw.text((x + 5, y + tile_h + 4), f"{timestamp:06.1f}s", fill="black", font=font)
            output = OUTPUT / f"window_{window_index:02d}_{start_index // per_sheet + 1:02d}.jpg"
            sheet.save(output, quality=94)
            print(output.relative_to(ROOT).as_posix())
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
