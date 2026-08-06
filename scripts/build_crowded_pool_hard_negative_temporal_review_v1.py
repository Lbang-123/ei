"""Extract short temporal bursts around V7's strongest new-video confusions.

Each burst is a semantic-review artifact only.  The centre frame was selected
because V7 predicted passive drowning on water-survival or swimming footage;
the surrounding frames are needed before deciding whether it is a valid
swimming hard negative.  No automatic target label is produced.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
VIDEO_ROOT = (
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
    / "v8_crowded_pool_hard_negative_temporal_review_v1"
)
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "crowded_pool_hard_negative_temporal_review_v1"
)
CENTRES = (
    ("DOD_105241449", 8.0, 0.527886),
    ("DOD_105241449", 24.0, 0.740114),
    ("DOD_105241449", 120.0, 0.527450),
    ("DOD_105241449", 128.0, 0.857627),
    ("DOD_105241449", 152.0, 0.543346),
    ("DOD_105241449", 184.0, 0.560298),
    ("DOD_105990766", 232.0, 0.292028),
    ("DOD_105990766", 296.0, 0.474398),
    ("DOD_105990766", 384.0, 0.099541),
)
OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)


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


def make_sheet(rows: list[dict[str, object]], target: Path) -> None:
    thumb_w, thumb_h, caption_h = 384, 216, 30
    canvas = Image.new("RGB", (thumb_w * len(rows), thumb_h + caption_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        with Image.open(Path(str(row["frame_path"]))).convert("RGB") as source:
            source.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            x = index * thumb_w + (thumb_w - source.width) // 2
            y = (thumb_h - source.height) // 2
            canvas.paste(source, (x, y))
        draw.text(
            (index * thumb_w + 6, thumb_h + 6),
            f"t={float(row['timestamp_s']):.1f}s ({float(row['offset_s']):+.0f}s)",
            fill="black",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=94)


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite temporal review output")
    frame_root = OUTPUT / "frames"
    sheet_root = REPORT / "temporal_sheets"
    frame_root.mkdir(parents=True)
    sheet_root.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    bursts: list[dict[str, object]] = []
    for video_id, centre, passive_confidence in CENTRES:
        video = VIDEO_ROOT / f"{video_id}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        burst_id = f"{video_id}_t{centre:07.1f}"
        burst_dir = frame_root / burst_id
        burst_dir.mkdir()
        burst_rows: list[dict[str, object]] = []
        for offset in OFFSETS:
            absolute = centre + offset
            frame = burst_dir / f"{burst_id}_offset_{offset:+04.1f}.jpg"
            run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{absolute:.3f}",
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
            row = {
                "burst_id": burst_id,
                "video_id": video_id,
                "centre_timestamp_s": centre,
                "offset_s": offset,
                "timestamp_s": absolute,
                "v7_centre_passive_conf": passive_confidence,
                "frame_path": str(frame.resolve()),
                "frame_sha256": sha256(frame),
                "temporal_semantic_decision": "",
                "eligible_for_training": False,
            }
            burst_rows.append(row)
            rows.append(row)
        sheet = sheet_root / f"{burst_id}.jpg"
        make_sheet(burst_rows, sheet)
        bursts.append(
            {
                "burst_id": burst_id,
                "video_id": video_id,
                "centre_timestamp_s": centre,
                "v7_centre_passive_conf": passive_confidence,
                "sheet": str(sheet.relative_to(ROOT)),
            }
        )

    with (REPORT / "review_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "TEMPORAL_HARD_NEGATIVE_REVIEW_READY_UNLABELED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bursts": bursts,
        "offsets_s": list(OFFSETS),
        "frames": len(rows),
        "automatic_labels": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
