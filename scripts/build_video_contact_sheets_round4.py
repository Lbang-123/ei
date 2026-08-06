#!/usr/bin/env python3
"""Build one-second timestamped review sheets for DVIDS video round 4."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round4" / "videos"
OUTPUT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round4" / "contact_sheets"
SAMPLE_SECONDS = 1.0
COLS, ROWS = 5, 5
TILE_WIDTH, TILE_HEIGHT, LABEL_HEIGHT = 320, 180, 30


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=17)
    for video_path in sorted(VIDEO_DIR.glob("*.mp4")):
        capture = cv2.VideoCapture(str(video_path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise OSError(video_path)
        duration = frame_count / fps
        samples: list[tuple[float, Image.Image]] = []
        for timestamp in [index * SAMPLE_SECONDS for index in range(math.ceil(duration / SAMPLE_SECONDS))]:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((TILE_WIDTH, TILE_HEIGHT), Image.Resampling.LANCZOS)
            samples.append((timestamp, image.copy()))
        capture.release()
        per_sheet = COLS * ROWS
        for start in range(0, len(samples), per_sheet):
            page = samples[start : start + per_sheet]
            sheet = Image.new("RGB", (COLS * TILE_WIDTH, ROWS * (TILE_HEIGHT + LABEL_HEIGHT)), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (timestamp, image) in enumerate(page):
                x = (index % COLS) * TILE_WIDTH
                y = (index // COLS) * (TILE_HEIGHT + LABEL_HEIGHT)
                sheet.paste(image, (x + (TILE_WIDTH - image.width) // 2, y + (TILE_HEIGHT - image.height) // 2))
                draw.rectangle((x, y, x + TILE_WIDTH - 1, y + TILE_HEIGHT + LABEL_HEIGHT - 1), outline="black")
                draw.text((x + 5, y + TILE_HEIGHT + 4), f"{timestamp:06.1f}s", fill="black", font=font)
            output = OUTPUT / f"{video_path.stem}_{start // per_sheet + 1:02d}.jpg"
            sheet.save(output, quality=93)
            print(output.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
