"""Build half-second review sheets for downloaded MCWSS remote segments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SEGMENTS = ROOT / "datasets" / "_staging" / "dvids_val_gap_remote_segments"
OUTPUT = ROOT / "reports" / "data_expansion_v7_review" / "mcwss_remote_segments_fine"
FILES = {
    "DOD_109610642_0225_0255.mp4": 225.0,
    "DOD_109610642_1060_1100.mp4": 1060.0,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Fine review exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    summary = []
    for filename, source_start in FILES.items():
        path = SEGMENTS / filename
        capture = cv2.VideoCapture(str(path))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps
        samples = []
        local_time = 0.0
        while local_time <= duration:
            capture.set(cv2.CAP_PROP_POS_MSEC, local_time * 1000.0)
            ok, frame = capture.read()
            if ok:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                samples.append((source_start + local_time, image))
            local_time += 0.5
        capture.release()
        outputs = []
        for offset in range(0, len(samples), 20):
            chunk = samples[offset : offset + 20]
            sheet = Image.new("RGB", (1600, 4 * 220), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (source_time, image) in enumerate(chunk):
                image.thumbnail((316, 180), Image.Resampling.LANCZOS)
                x = (index % 5) * 320 + (316 - image.width) // 2
                y = (index // 5) * 220 + 32
                sheet.paste(image, (x, y))
                draw.text(
                    ((index % 5) * 320 + 4, (index // 5) * 220 + 6),
                    f"DOD_109610642 | {source_time:07.1f}s",
                    fill="black",
                    font=font(16),
                )
            output = OUTPUT / f"{Path(filename).stem}_{offset // 20 + 1:02d}.jpg"
            sheet.save(output, quality=92)
            outputs.append(output.relative_to(ROOT).as_posix())
        summary.append(
            {
                "segment": path.relative_to(ROOT).as_posix(),
                "segment_sha256": sha256(path),
                "source_start_s": source_start,
                "duration_s": duration,
                "sample_interval_s": 0.5,
                "samples": len(samples),
                "sheets": outputs,
                "review_status": "fine_sheets_ready_not_yet_reviewed",
            }
        )
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
