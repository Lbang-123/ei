"""Build a sparse, unlabeled visual review of three verified public DVIDS videos.

The output is intentionally kept outside every train/val/test split.  Frames are
sampled only to locate useful drowning/rescue intervals for later semantic
review; no frame receives an automatic drowning-state label.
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
    / "v8_crowded_pool_public_video_candidates"
    / "videos"
)
OUTPUT = (
    ROOT
    / "datasets"
    / "_staging"
    / "v8_crowded_pool_public_video_visual_review_v1"
)
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "crowded_pool_public_video_visual_review_v1"
)
VIDEO_NAMES = (
    "DOD_105241449.mp4",
    "DOD_105990766.mp4",
    "DOD_111035750.mp4",
)
INTERVAL_SECONDS = 8.0
FRAMES_PER_SHEET = 16
THUMB_WIDTH = 384
THUMB_HEIGHT = 216
CAPTION_HEIGHT = 28


def run(command: list[str]) -> str:
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    return completed.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def probe(path: Path) -> dict[str, object]:
    raw = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    parsed = json.loads(raw)
    stream = parsed["streams"][0]
    return {
        "duration_s": float(parsed["format"]["duration"]),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "avg_frame_rate": stream.get("avg_frame_rate", ""),
        "nb_frames": stream.get("nb_frames", ""),
    }


def make_sheet(rows: list[dict[str, object]], target: Path) -> None:
    columns = 4
    row_count = math.ceil(len(rows) / columns)
    canvas = Image.new(
        "RGB",
        (THUMB_WIDTH * columns, (THUMB_HEIGHT + CAPTION_HEIGHT) * row_count),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        with Image.open(Path(str(row["frame_path"]))).convert("RGB") as source:
            source.thumbnail(
                (THUMB_WIDTH, THUMB_HEIGHT), Image.Resampling.LANCZOS
            )
            left = (index % columns) * THUMB_WIDTH
            top = (index // columns) * (THUMB_HEIGHT + CAPTION_HEIGHT)
            x = left + (THUMB_WIDTH - source.width) // 2
            y = top + (THUMB_HEIGHT - source.height) // 2
            canvas.paste(source, (x, y))
        draw.text(
            (left + 7, top + THUMB_HEIGHT + 6),
            f"{row['video_id']}  t={float(row['timestamp_s']):.1f}s",
            fill="black",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=94)


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite an existing visual review")
    missing = [name for name in VIDEO_NAMES if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source videos: {missing}")

    frame_root = OUTPUT / "frames"
    sheet_root = REPORT / "contact_sheets"
    frame_root.mkdir(parents=True)
    sheet_root.mkdir(parents=True)

    manifest: list[dict[str, object]] = []
    videos: list[dict[str, object]] = []
    for video_name in VIDEO_NAMES:
        video = SOURCE / video_name
        video_id = video.stem
        metadata = probe(video)
        duration = float(metadata["duration_s"])
        timestamps = [
            round(value, 3)
            for value in (
                index * INTERVAL_SECONDS
                for index in range(math.ceil(duration / INTERVAL_SECONDS))
            )
            if value < duration - 0.05
        ]
        video_rows: list[dict[str, object]] = []
        video_frame_dir = frame_root / video_id
        video_frame_dir.mkdir()
        for index, timestamp in enumerate(timestamps):
            frame = video_frame_dir / f"{video_id}_t{timestamp:08.3f}.jpg"
            run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{timestamp:.3f}",
                    "-i",
                    str(video),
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
            row = {
                "video_id": video_id,
                "source_video": str(video.resolve()),
                "source_video_sha256": sha256(video),
                "sample_index": index,
                "timestamp_s": timestamp,
                "frame_path": str(frame.resolve()),
                "frame_sha256": sha256(frame),
                "width": width,
                "height": height,
                "semantic_decision": "",
                "review_note": "",
                "eligible_for_training": False,
            }
            video_rows.append(row)
            manifest.append(row)
        sheets: list[str] = []
        for page, start in enumerate(range(0, len(video_rows), FRAMES_PER_SHEET), 1):
            target = sheet_root / f"{video_id}_page_{page:02d}.jpg"
            make_sheet(video_rows[start : start + FRAMES_PER_SHEET], target)
            sheets.append(str(target.relative_to(ROOT)))
        videos.append(
            {
                "video_id": video_id,
                "source_video": str(video.relative_to(ROOT)),
                "source_video_bytes": video.stat().st_size,
                "source_video_sha256": sha256(video),
                **metadata,
                "sampled_frames": len(video_rows),
                "contact_sheets": sheets,
            }
        )

    fields = list(manifest[0])
    with (REPORT / "review_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    summary = {
        "status": "CROWDED_POOL_PUBLIC_VIDEO_VISUAL_REVIEW_READY_UNLABELED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_interval_s": INTERVAL_SECONDS,
        "videos": videos,
        "total_sparse_frames": len(manifest),
        "automatic_behavior_labels": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
        "next_step": "visual review to locate candidate intervals, then denser temporal review",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
