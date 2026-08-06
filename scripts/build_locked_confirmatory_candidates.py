#!/usr/bin/env python3
"""Extract deterministic, source-grouped confirmatory annotation candidates.

This script does not create labels and does not run the drowning detector.  It
only materializes frames from independently sourced public-domain DVIDS clips
that were selected after the seed-0 checkpoint and inference settings were
locked.  The intended class is an annotation routing hint, not ground truth.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "datasets" / "_staging" / "locked_holdout_sources" / "proxy"
OUTPUT = ROOT / "datasets" / "drowning_locked_confirmatory_v1_candidates"
REPORT = ROOT / "reports" / "locked_confirmatory_v1"


@dataclass(frozen=True)
class Interval:
    start_s: float
    end_s: float
    sample_fps: float
    intended_class: int
    rationale: str


@dataclass(frozen=True)
class Source:
    stem: str
    video_id: int
    title: str
    page_url: str
    media_url: str
    intervals: tuple[Interval, ...]


SOURCES = (
    Source(
        stem="DOD_110843934",
        video_id=954300,
        title="Train the Trainer Rescue Watercraft course at MCBH",
        page_url="https://www.dvidshub.net/video/954300/train-trainer-rescue-watercraft-course-mcbh",
        media_url="https://d34w7g4gy10iej.cloudfront.net/video/2503/DOD_110843934/DOD_110843934.mp4",
        intervals=(
            Interval(45.0, 50.0, 3.0, 0, "visible raised-arm distress role before pickup"),
        ),
    ),
    Source(
        stem="DOD_100772891",
        video_id=285249,
        title="Soldier Lifeguard Class",
        page_url="https://www.dvidshub.net/video/285249/soldier-lifeguard-class",
        media_url="https://d34w7g4gy10iej.cloudfront.net/video/1303/DOD_100772891/DOD_100772891-720x406-800k.mp4",
        intervals=(
            Interval(4.0, 7.0, 3.0, 0, "surface struggle during explicit drowning-victim drill"),
            Interval(40.0, 44.0, 3.0, 0, "surface rescue drill; retain only visibly struggling targets"),
            Interval(18.0, 23.0, 3.0, 2, "unassisted horizontal swimming"),
            Interval(36.0, 39.5, 3.0, 2, "unassisted underwater swimming"),
        ),
    ),
    Source(
        stem="DOD_102364272",
        video_id=398454,
        title="Yongsan Lifeguard Course",
        page_url="https://www.dvidshub.net/video/398454/yongsan-lifeguard-course",
        media_url="https://d34w7g4gy10iej.cloudfront.net/video/1504/DOD_102364272/DOD_102364272-1024x576-1769k.mp4",
        intervals=(
            Interval(10.0, 23.0, 2.0, 1, "face-up passive victim tow and support"),
            Interval(42.0, 59.0, 2.0, 1, "submerged/passive victim recovery and face-up support"),
        ),
    ),
    Source(
        stem="DOD_110479995",
        video_id=932599,
        title="American Red Cross Lifeguard Course",
        page_url="https://www.dvidshub.net/video/932599/american-red-cross-lifeguard-course",
        media_url="https://d34w7g4gy10iej.cloudfront.net/video/2408/DOD_110479995/DOD_110479995.mp4",
        intervals=(
            Interval(7.0, 13.0, 3.0, 2, "unassisted underwater and surface swimming"),
            Interval(52.0, 59.0, 3.0, 2, "entry followed by unassisted swimming"),
        ),
    ),
)

CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("candidate output already exists; do not silently overwrite a locked set")

    image_dir = OUTPUT / "images" / "test"
    image_dir.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []
    counts = {class_id: 0 for class_id in CLASS_NAMES}

    for source in SOURCES:
        video_path = STAGING / f"{source.stem}_review.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise OSError(f"could not open {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        duration_s = frame_count / fps
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            capture.release()
            raise ValueError(f"invalid video metadata: {video_path}")

        selected: dict[int, Interval] = {}
        for interval in source.intervals:
            if not (0 <= interval.start_s < interval.end_s <= duration_s + 0.05):
                capture.release()
                raise ValueError(f"interval outside source duration: {source.stem} {interval}")
            step = fps / interval.sample_fps
            sample = 0
            while True:
                frame_index = int(round(interval.start_s * fps + sample * step))
                timestamp_s = frame_index / fps
                if timestamp_s > interval.end_s + 1e-9:
                    break
                selected.setdefault(frame_index, interval)
                sample += 1

        selected_indices = sorted(selected)
        selected_position = 0
        frame_index = 0
        while selected_position < len(selected_indices):
            ok, frame = capture.read()
            if not ok:
                break
            target_index = selected_indices[selected_position]
            if frame_index == target_index:
                interval = selected[target_index]
                timestamp_s = frame_index / fps
                class_name = CLASS_NAMES[interval.intended_class]
                filename = f"{source.stem}_{frame_index:07d}_{class_name}.jpg"
                output_path = image_dir / filename
                if not cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    capture.release()
                    raise OSError(f"failed to write {output_path}")
                rows.append(
                    {
                        "image": output_path.relative_to(OUTPUT).as_posix(),
                        "source_stem": source.stem,
                        "dvids_video_id": source.video_id,
                        "source_frame_index": frame_index,
                        "timestamp_s": f"{timestamp_s:.6f}",
                        "intended_class_id": interval.intended_class,
                        "intended_class_name": class_name,
                        "annotation_status": "candidate_not_ground_truth",
                        "rationale": interval.rationale,
                        "page_url": source.page_url,
                    }
                )
                counts[interval.intended_class] += 1
                selected_position += 1
            frame_index += 1
        capture.release()
        if selected_position != len(selected_indices):
            raise RuntimeError(f"decoded only {selected_position}/{len(selected_indices)} samples for {source.stem}")

        source_rows.append(
            {
                "source_stem": source.stem,
                "dvids_video_id": source.video_id,
                "title": source.title,
                "page_url": source.page_url,
                "media_url": source.media_url,
                "local_proxy": video_path.relative_to(ROOT).as_posix(),
                "local_proxy_sha256": sha256(video_path),
                "duration_s": f"{duration_s:.6f}",
                "width": width,
                "height": height,
                "rights": "DVIDS page marks work PUBLIC DOMAIN; no asset-specific restriction found",
                "use": "confirmatory annotation candidate only",
            }
        )

    with (OUTPUT / "candidate_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (REPORT / "source_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)

    summary = {
        "status": "annotation_candidates_only",
        "physical_frames": len(rows),
        "source_sessions": len(source_rows),
        "intended_class_frame_counts": {
            CLASS_NAMES[class_id]: count for class_id, count in counts.items()
        },
        "warning": "Intended classes are routing hints. No image becomes ground truth until boxes and behavior labels pass manual review.",
    }
    (REPORT / "candidate_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
