"""Build quarter-second Iowa B-roll sheets for passive and hard-negative review."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
VIDEO = (
    ROOT
    / "datasets"
    / "_staging"
    / "dvids_val_gap_candidates"
    / "videos"
    / "DOD_109697644.mp4"
)
OUTPUT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "dvids_val_gap_candidates"
    / "iowa_fine_review"
)
WINDOWS = {
    "crowded_pool_and_passive_float": (31.0, 62.0),
    "crowded_pool_swimming_negative": (83.0, 99.0),
}
STEP = 0.25


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Fine review already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise OSError(VIDEO)
    summary = []
    for name, (start, end) in WINDOWS.items():
        samples = []
        timestamp = start
        while timestamp <= end + 1e-9:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                samples.append((timestamp, Image.fromarray(rgb)))
            timestamp += STEP
        paths = []
        for offset in range(0, len(samples), 25):
            chunk = samples[offset : offset + 25]
            sheet = Image.new("RGB", (1600, 5 * 215), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (time_s, image) in enumerate(chunk):
                image.thumbnail((316, 180), Image.Resampling.LANCZOS)
                x = (index % 5) * 320 + (316 - image.width) // 2
                y = (index // 5) * 215 + 30
                sheet.paste(image, (x, y))
                draw.text(
                    ((index % 5) * 320 + 4, (index // 5) * 215 + 5),
                    f"DOD_109697644 | {time_s:06.2f}s",
                    fill="black",
                    font=font(16),
                )
            path = OUTPUT / f"{name}_{offset // 25 + 1:02d}.jpg"
            sheet.save(path, quality=93)
            paths.append(path.relative_to(ROOT).as_posix())
        summary.append(
            {
                "window": name,
                "start_s": start,
                "end_s": end,
                "step_s": STEP,
                "samples": len(samples),
                "sheets": paths,
                "review_status": "fine_sheets_ready_not_yet_reviewed",
            }
        )
    capture.release()
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
