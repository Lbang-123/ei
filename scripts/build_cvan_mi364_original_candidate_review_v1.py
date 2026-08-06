"""Extract sparse original-quality MI-364 frames for annotation review.

Timestamps were selected only after reviewing the continuous low-resolution
derivative.  The output remains an unlabeled staging pack until boxes and
behavior semantics are independently checked.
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
    / "MI-364.original.mp4"
)
OUTPUT = ROOT / "datasets" / "_staging" / "v8_cvan_mi364_original_candidates_v1"
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "cvan_mi364_original_candidates_v1"
)
TIMESTAMPS = (52.0, 56.0, 60.0, 80.0, 86.0, 92.0, 98.0, 104.0, 108.0)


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
    thumb_width, thumb_height, caption_height, columns = 540, 360, 34, 3
    row_count = math.ceil(len(rows) / columns)
    canvas = Image.new(
        "RGB",
        (thumb_width * columns, (thumb_height + caption_height) * row_count),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        with Image.open(Path(str(row["frame_path"]))).convert("RGB") as image:
            image.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            left = (index % columns) * thumb_width
            top = (index // columns) * (thumb_height + caption_height)
            canvas.paste(
                image,
                (
                    left + (thumb_width - image.width) // 2,
                    top + (thumb_height - image.height) // 2,
                ),
            )
        draw.text(
            (left + 8, top + thumb_height + 8),
            f"candidate {int(row['candidate_index']):02d} | t={float(row['timestamp_s']):.1f}s",
            fill="black",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=95)


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite original candidate review")
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    if SOURCE.stat().st_size != 558_198_142:
        raise RuntimeError("Unexpected original MP4 byte length")

    frames = OUTPUT / "images"
    frames.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    source_hash = sha256(SOURCE)
    expected_hash = "803FA67914848059F579BC8FBF5B1A322115D01C0EE66886B721219DF345DA5E"
    if source_hash != expected_hash:
        raise RuntimeError("Original MP4 SHA-256 mismatch")

    for index, timestamp in enumerate(TIMESTAMPS, 1):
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
                "candidate_index": index,
                "source_id": "CVAN_MI-364",
                "source_group": "CVAN_MI_364_single_1989_training_event",
                "event_group": "CVAN_MI-364_1989_near_drowning_simulation",
                "timestamp_s": timestamp,
                "frame_path": str(frame.resolve()),
                "frame_sha256": sha256(frame),
                "width": width,
                "height": height,
                "behavior_semantic_decision": "",
                "box_review_status": "",
                "victim_area_percent": "",
                "eligible_for_training": False,
                "review_note": "",
            }
        )

    make_sheet(rows, REPORT / "original_candidate_contact_sheet.jpg")
    with (REPORT / "candidate_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "CVAN_MI364_ORIGINAL_CANDIDATES_READY_UNLABELED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": str(SOURCE.relative_to(ROOT)),
        "source_video_bytes": SOURCE.stat().st_size,
        "source_video_sha256": source_hash,
        "source_md5_verified_against_repository": True,
        "source_sha1_verified_against_repository": True,
        "license": "CC BY 3.0",
        "candidate_frames": len(rows),
        "independent_events": 1,
        "automatic_labels": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
        "next_step": "frame-level box and semantic review; retain a sparse subset only",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
