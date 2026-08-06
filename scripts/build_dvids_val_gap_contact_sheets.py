"""Build three-second coarse contact sheets for val-gap candidate videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_val_gap_candidates"
MANIFEST = REPORT / "source_manifest.json"
OUTPUT = REPORT / "coarse_contact_sheets_3s"


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Contact sheets already exist: {output}")
    sources = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    if isinstance(sources, dict):
        sources = [sources]
    output.mkdir(parents=True)
    summary = []
    for source in sources:
        video_path = ROOT / source["local_video"]
        capture = cv2.VideoCapture(str(video_path))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frames / fps
        samples = []
        timestamp = 0.0
        while timestamp <= duration:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                samples.append((timestamp, Image.fromarray(rgb)))
            timestamp += 3.0
        capture.release()

        source_dir = output / source["stem"]
        source_dir.mkdir()
        sheet_paths = []
        for offset in range(0, len(samples), 16):
            chunk = samples[offset : offset + 16]
            sheet = Image.new("RGB", (1280, 4 * 210), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (time_s, image) in enumerate(chunk):
                image.thumbnail((316, 178), Image.Resampling.LANCZOS)
                x = (index % 4) * 320 + (316 - image.width) // 2
                y = (index // 4) * 210 + 28
                sheet.paste(image, (x, y))
                draw.text(
                    ((index % 4) * 320 + 4, (index // 4) * 210 + 4),
                    f'{source["stem"]} | {time_s:06.1f}s',
                    fill="black",
                    font=font(16),
                )
            path = source_dir / f"sheet_{offset // 16 + 1:02d}.jpg"
            sheet.save(path, quality=90)
            sheet_paths.append(path.relative_to(ROOT).as_posix())
        summary.append(
            {
                "stem": source["stem"],
                "duration_s": duration,
                "fps": fps,
                "sample_interval_s": 3.0,
                "samples": len(samples),
                "sheets": sheet_paths,
                "review_status": "coarse_sheets_ready_not_yet_reviewed",
            }
        )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
