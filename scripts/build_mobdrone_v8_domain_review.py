"""Build an unlabeled visual-domain review sample from verified MOBDrone videos.

Six clips spanning both recording sessions and multiple flight heights are
extracted from the already checksum-verified official archive.  Sparse frames
and contact sheets are produced for behavior-semantic review only; no COCO
person box is converted to a drowning-state label.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "datasets" / "_staging" / "mobdrone_v7" / "MOBDrone_videos.zip"
VERIFICATION = ROOT / "reports" / "data_expansion_v7_review" / "mobdrone_v7" / "source_verification.json"
OUTPUT = ROOT / "datasets" / "_staging" / "mobdrone_v8_domain_review_v1"
REPORT = ROOT / "reports" / "data_expansion_v8_review" / "mobdrone_v8_domain_review_v1"
EXPECTED_ARCHIVE_BYTES = 5_455_391_169
EXPECTED_ARCHIVE_MD5 = "250C19FDD6FB0B5AA5FA43E5AD140306"

SELECTED = (
    "video_split_fullhd/DJI_0804_0003_10m.mp4",
    "video_split_fullhd/DJI_0804_0001_30m_1.mp4",
    "video_split_fullhd/DJI_0804_0010_60m.mp4",
    "video_split_fullhd/DJI_0915_0031_20m.mp4",
    "video_split_fullhd/DJI_0915_0001_40m.mp4",
    "video_split_fullhd/DJI_0915_0005_60m.mp4",
)
FRACTIONS = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def duration_seconds(video: Path) -> float:
    raw = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video),
        ]
    )
    return float(json.loads(raw)["format"]["duration"])


def contact_sheet(frame_rows: list[dict[str, object]], target: Path) -> None:
    thumb_w, thumb_h = 480, 270
    caption_h = 34
    canvas = Image.new("RGB", (thumb_w * 3, (thumb_h + caption_h) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(frame_rows):
        with Image.open(Path(str(row["frame_path"]))).convert("RGB") as image:
            image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            x = (index % 3) * thumb_w + (thumb_w - image.width) // 2
            y = (index // 3) * (thumb_h + caption_h) + (thumb_h - image.height) // 2
            canvas.paste(image, (x, y))
        caption_y = (index // 3) * (thumb_h + caption_h) + thumb_h + 5
        draw.text(
            ((index % 3) * thumb_w + 8, caption_y),
            f"t={float(row['timestamp_s']):.2f}s ({float(row['fraction']):.0%})",
            fill="black",
            font=font,
        )
    canvas.save(target, quality=94)


def main() -> None:
    for path in (OUTPUT, REPORT):
        if path.exists():
            raise FileExistsError(f"Refusing existing review output: {path}")
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    observed = verification["video_archive"]
    if (
        ARCHIVE.stat().st_size != EXPECTED_ARCHIVE_BYTES
        or observed["md5_observed"].upper() != EXPECTED_ARCHIVE_MD5
        or not observed["checksum_verified"]
    ):
        raise RuntimeError("Official MOBDrone archive verification gate failed")

    video_dir = OUTPUT / "videos"
    frame_dir = OUTPUT / "frames"
    sheet_dir = REPORT / "contact_sheets"
    video_dir.mkdir(parents=True)
    frame_dir.mkdir(parents=True)
    sheet_dir.mkdir(parents=True)

    all_rows: list[dict[str, object]] = []
    videos: list[dict[str, object]] = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        available = set(archive.namelist())
        missing = set(SELECTED) - available
        if missing:
            raise RuntimeError(f"Selected archive entries missing: {sorted(missing)}")
        for member in SELECTED:
            name = Path(member).name
            target_video = video_dir / name
            with archive.open(member) as source, target_video.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            duration = duration_seconds(target_video)
            clip_rows: list[dict[str, object]] = []
            for index, fraction in enumerate(FRACTIONS):
                timestamp = max(0.0, min(duration - 0.05, duration * fraction))
                target_frame = frame_dir / f"{target_video.stem}_review_{index:02d}.jpg"
                run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{timestamp:.6f}",
                        "-i",
                        str(target_video),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "2",
                        "-y",
                        str(target_frame),
                    ]
                )
                with Image.open(target_frame) as image:
                    width, height = image.size
                row = {
                    "session": target_video.stem.split("_")[1],
                    "clip": target_video.stem,
                    "archive_member": member,
                    "fraction": fraction,
                    "timestamp_s": round(timestamp, 6),
                    "duration_s": round(duration, 6),
                    "frame_path": str(target_frame.resolve()),
                    "frame_sha256": sha256(target_frame),
                    "width": width,
                    "height": height,
                    "behavior_label": "",
                    "review_note": "",
                    "eligible_for_training": False,
                }
                clip_rows.append(row)
                all_rows.append(row)
            sheet = sheet_dir / f"{target_video.stem}.jpg"
            contact_sheet(clip_rows, sheet)
            videos.append(
                {
                    "archive_member": member,
                    "local_video": str(target_video.relative_to(ROOT)),
                    "bytes": target_video.stat().st_size,
                    "sha256": sha256(target_video),
                    "duration_s": round(duration, 6),
                    "contact_sheet": str(sheet.relative_to(ROOT)),
                }
            )

    fields = list(all_rows[0])
    with (REPORT / "review_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {
        "status": "MOBDRONE_DOMAIN_REVIEW_READY_UNLABELED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "official_record": "https://zenodo.org/records/5996890",
        "license": "CC BY 4.0",
        "archive_md5_verified": EXPECTED_ARCHIVE_MD5,
        "selected_clips": len(videos),
        "sessions": sorted({row["session"] for row in all_rows}),
        "sparse_review_frames": len(all_rows),
        "fractions": list(FRACTIONS),
        "videos": videos,
        "automatic_behavior_labels": False,
        "person_boxes_mapped_to_drowning_state": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
        "next_step": "visual semantic review before any larger extraction",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
