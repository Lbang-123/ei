#!/usr/bin/env python3
"""Build quarter-second review sheets for plausible passive-victim windows."""

from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round4" / "videos"
OUTPUT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round4" / "fine_review"
WINDOWS = {
    "DOD_100778055": ((21.5, 27.5), (38.5, 44.5), (51.5, 55.5), (61.5, 66.5), (74.5, 85.5), (106.5, 110.5)),
    "DOD_102518540": ((30.5, 39.5), (53.5, 59.5), (63.5, 67.5), (70.5, 72.5), (78.5, 80.5)),
}
STEP = 0.25
COLS, ROWS = 5, 5
TILE_WIDTH, TILE_HEIGHT, LABEL_HEIGHT = 320, 180, 30


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=17)
    for stem, windows in WINDOWS.items():
        cap = cv2.VideoCapture(str(VIDEO_DIR / f"{stem}.mp4"))
        if not cap.isOpened():
            raise OSError(stem)
        for window_index, (start, end) in enumerate(windows, 1):
            samples: list[tuple[float, Image.Image]] = []
            timestamp = start
            while timestamp <= end + 1e-9:
                cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ok, frame = cap.read()
                if ok:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(rgb)
                    image.thumbnail((TILE_WIDTH, TILE_HEIGHT), Image.Resampling.LANCZOS)
                    samples.append((timestamp, image.copy()))
                timestamp += STEP
            per_sheet = COLS * ROWS
            for start_index in range(0, len(samples), per_sheet):
                page = samples[start_index : start_index + per_sheet]
                sheet = Image.new("RGB", (COLS * TILE_WIDTH, ROWS * (TILE_HEIGHT + LABEL_HEIGHT)), "white")
                draw = ImageDraw.Draw(sheet)
                for index, (timestamp, image) in enumerate(page):
                    x = (index % COLS) * TILE_WIDTH
                    y = (index // COLS) * (TILE_HEIGHT + LABEL_HEIGHT)
                    sheet.paste(image, (x + (TILE_WIDTH - image.width) // 2, y + (TILE_HEIGHT - image.height) // 2))
                    draw.rectangle((x, y, x + TILE_WIDTH - 1, y + TILE_HEIGHT + LABEL_HEIGHT - 1), outline="black")
                    draw.text((x + 5, y + TILE_HEIGHT + 4), f"{timestamp:06.2f}s", fill="black", font=font)
                output = OUTPUT / f"{stem}_window_{window_index:02d}_{start_index // per_sheet + 1:02d}.jpg"
                sheet.save(output, quality=94)
                print(output.relative_to(ROOT).as_posix())
        cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
