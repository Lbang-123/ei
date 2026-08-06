"""Sample the large MCWSS Rescues video remotely without full download."""

from __future__ import annotations

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "mcwss_rescues_remote_coarse"
URL = "https://d34w7g4gy10iej.cloudfront.net/video/2305/DOD_109610642/DOD_109610642.mp4"
PAGE = (
    ROOT
    / "datasets"
    / "_staging"
    / "dvids_val_gap_candidates_round2"
    / "pages"
    / "DOD_109610642.html"
)
DURATION = 1398.333333
INTERVAL = 60.0


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def sample(timestamp: float) -> tuple[float, Path]:
    path = REPORT / "frames" / f"frame_{timestamp:07.1f}s.jpg"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            URL,
            "-frames:v",
            "1",
            "-vf",
            "scale=640:-1",
            "-y",
            str(path),
        ],
        check=True,
    )
    return timestamp, path


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Remote coarse review already exists: {REPORT}")
    (REPORT / "frames").mkdir(parents=True)
    timestamps = [float(value) for value in range(0, int(DURATION) + 1, int(INTERVAL))]
    with ThreadPoolExecutor(max_workers=4) as executor:
        samples = sorted(executor.map(sample, timestamps))

    sheets = []
    for offset in range(0, len(samples), 12):
        chunk = samples[offset : offset + 12]
        sheet = Image.new("RGB", (1280, 3 * 230), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (timestamp, path) in enumerate(chunk):
            image = Image.open(path).convert("RGB")
            image.thumbnail((316, 190), Image.Resampling.LANCZOS)
            x = (index % 4) * 320 + (316 - image.width) // 2
            y = (index // 4) * 230 + 30
            sheet.paste(image, (x, y))
            draw.text(
                ((index % 4) * 320 + 4, (index // 4) * 230 + 5),
                f"DOD_109610642 | {timestamp:07.1f}s",
                fill="black",
                font=font(16),
            )
        path = REPORT / f"sheet_{offset // 12 + 1:02d}.jpg"
        sheet.save(path, quality=91)
        sheets.append(path.relative_to(ROOT).as_posix())

    page_bytes = PAGE.read_bytes()
    summary = {
        "status": "REMOTE_COARSE_REVIEW_READY",
        "page_url": "https://www.dvidshub.net/video/881812/mcwss-rescues",
        "media_url": URL,
        "public_domain_marking_verified_in_archived_page": "PUBLIC DOMAIN" in page_bytes.decode(
            "utf-8", errors="replace"
        ).upper(),
        "archived_page": PAGE.relative_to(ROOT).as_posix(),
        "archived_page_sha256": hashlib.sha256(page_bytes).hexdigest().upper(),
        "duration_s": DURATION,
        "sample_interval_s": INTERVAL,
        "samples": len(samples),
        "full_video_downloaded": False,
        "sheets": sheets,
        "review_status": "coarse_sheets_ready_not_yet_reviewed",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
