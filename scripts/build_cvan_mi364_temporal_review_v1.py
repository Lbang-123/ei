"""Build an unlabeled temporal review for the verified CVAN MI-364 video.

The low-resolution OGV is used only to locate semantically defensible moments
before acquiring frames from the original MP4.  No automatic class labels are
created and no training split is modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "datasets"
    / "_staging"
    / "government_rescue_video_candidates_v1"
    / "CVAN_MI_364"
    / "MI-364.review_derivative.ogv"
)
OUTPUT = (
    ROOT
    / "datasets"
    / "_staging"
    / "v8_cvan_mi364_temporal_review_v1"
)
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "cvan_mi364_temporal_review_v1"
)

# Broad windows cover the initial motionless float and the later approach/tow.
WINDOWS = ((30.0, 64.0), (74.0, 112.0))
INTERVAL_SECONDS = 2.0
FRAMES_PER_SHEET = 20
THUMB_WIDTH = 400
THUMB_HEIGHT = 300
CAPTION_HEIGHT = 30


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def make_sheet(rows: list[dict[str, object]], target: Path) -> None:
    columns = 5
    row_count = math.ceil(len(rows) / columns)
    canvas = Image.new(
        "RGB",
        (THUMB_WIDTH * columns, (THUMB_HEIGHT + CAPTION_HEIGHT) * row_count),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        with Image.open(Path(str(row["frame_path"]))).convert("RGB") as image:
            image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT), Image.Resampling.LANCZOS)
            left = (index % columns) * THUMB_WIDTH
            top = (index // columns) * (THUMB_HEIGHT + CAPTION_HEIGHT)
            canvas.paste(
                image,
                (
                    left + (THUMB_WIDTH - image.width) // 2,
                    top + (THUMB_HEIGHT - image.height) // 2,
                ),
            )
        draw.text(
            (left + 8, top + THUMB_HEIGHT + 7),
            f"review {int(row['review_index']):02d} | t={float(row['timestamp_s']):.1f}s",
            fill="black",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=95)


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite an existing temporal review")
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    frames = OUTPUT / "frames"
    sheets = REPORT / "contact_sheets"
    frames.mkdir(parents=True)
    sheets.mkdir(parents=True)
    source_hash = sha256(SOURCE)

    timestamps: list[float] = []
    for start, end in WINDOWS:
        value = start
        while value <= end + 1e-6:
            timestamps.append(round(value, 3))
            value += INTERVAL_SECONDS

    rows: list[dict[str, object]] = []
    for index, timestamp in enumerate(timestamps, 1):
        frame = frames / f"CVAN_MI-364_t{timestamp:07.3f}.jpg"
        run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(SOURCE),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-y",
                str(frame),
            ]
        )
        with Image.open(frame) as image:
            width, height = image.size
        rows.append(
            {
                "review_index": index,
                "source_id": "CVAN_MI-364",
                "event_group": "CVAN_MI-364_1989_near_drowning_simulation",
                "timestamp_s": timestamp,
                "frame_path": str(frame.resolve()),
                "frame_sha256": sha256(frame),
                "width": width,
                "height": height,
                "victim_visible": "",
                "temporal_behavior_decision": "",
                "candidate_scale_estimate": "",
                "review_note": "",
                "eligible_for_original_mp4_extraction": False,
            }
        )

    for page, start in enumerate(range(0, len(rows), FRAMES_PER_SHEET), 1):
        make_sheet(
            rows[start : start + FRAMES_PER_SHEET],
            sheets / f"CVAN_MI-364_page_{page:02d}.jpg",
        )

    with (REPORT / "review_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "status": "CVAN_MI364_TEMPORAL_REVIEW_READY_UNLABELED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_review_derivative": str(SOURCE.relative_to(ROOT)),
        "source_review_derivative_sha256": source_hash,
        "license": "CC BY 3.0 (verified in the City of Vancouver Archives entry)",
        "windows_s": WINDOWS,
        "sampling_interval_s": INTERVAL_SECONDS,
        "frames": len(rows),
        "automatic_behavior_labels": False,
        "original_mp4_training_frames_extracted": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
        "next_step": "manual temporal review, then acquire only approved timestamps from the original MP4",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
