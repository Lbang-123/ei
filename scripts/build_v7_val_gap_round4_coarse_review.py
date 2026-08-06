"""Extract sparse, timestamped review frames from round-4 public-source videos."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_val_gap_round4_candidates"
MANIFEST = REPORT / "source_manifest.json"
FRAME_DIR = ROOT / "datasets" / "_staging" / "v7_val_gap_round4_candidates" / "coarse_frames_3s"
SHEET_DIR = REPORT / "coarse_review_sheets_3s"
CSV_PATH = REPORT / "coarse_frame_manifest.csv"


def get_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def main() -> None:
    if FRAME_DIR.exists() or SHEET_DIR.exists() or CSV_PATH.exists():
        raise FileExistsError("Round-4 coarse review outputs already exist; refusing to overwrite")
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    FRAME_DIR.mkdir(parents=True)
    SHEET_DIR.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    for source in sources:
        video = ROOT / source["local_video"]
        total = duration(video)
        # 3-second spacing is deliberately coarse: it is for source triage, not training.
        for timestamp in range(0, max(1, int(total)), 3):
            if timestamp >= total:
                continue
            filename = f"{source['stem']}_t{timestamp:04d}.jpg"
            output = FRAME_DIR / filename
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", str(timestamp), "-i", str(video), "-frames:v", "1", "-q:v", "2", str(output)],
                check=True,
            )
            rows.append({
                "source_id": source["stem"],
                "production_group": source["production_group"],
                "timestamp_s": timestamp,
                "image": output.relative_to(ROOT).as_posix(),
            })
        print(f"extracted {source['stem']}", flush=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_id", "production_group", "timestamp_s", "image"])
        writer.writeheader()
        writer.writerows(rows)
    for start in range(0, len(rows), 20):
        chunk = rows[start : start + 20]
        sheet = Image.new("RGB", (1600, 880), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chunk):
            with Image.open(ROOT / str(row["image"])) as handle:
                image = handle.convert("RGB")
            image.thumbnail((316, 180), Image.Resampling.LANCZOS)
            col, line = index % 5, index // 5
            x, y = col * 320 + (316 - image.width) // 2, line * 220 + 34
            sheet.paste(image, (x, y))
            draw.text((col * 320 + 4, line * 220 + 5), f"{row['source_id']} | {row['timestamp_s']}s", fill="black", font=get_font(14))
        sheet.save(SHEET_DIR / f"sheet_{start // 20 + 1:03d}.jpg", quality=93)
    print(f"wrote {len(rows)} frames and {(len(rows) + 19) // 20} sheets", flush=True)


if __name__ == "__main__":
    main()
