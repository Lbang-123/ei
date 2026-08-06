#!/usr/bin/env python3
"""Create provenance-review and video-event annotation templates."""

from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
YOUTUBE_FRAME_RE = re.compile(r"(?:^|[/\\])yt-([A-Za-z0-9_-]{11})-\d+", re.IGNORECASE)


def infer_source_metadata(image_path: str) -> dict[str, str]:
    """Return filename-derived provenance without claiming human verification."""
    match = YOUTUBE_FRAME_RE.search(image_path)
    if not match:
        return {}
    video_id = match.group(1)
    return {
        "source_type": "youtube_video",
        "source_url": f"https://www.youtube.com/watch?v={video_id}",
        "video_id": f"youtube:{video_id}",
        "inference_basis": "filename_pattern",
    }


def create_source_template() -> Path:
    source = ROOT / "reports" / "data_audit_clean" / "image_manifest.csv"
    output = ROOT / "data" / "source_metadata_template.csv"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    existing = {}
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as handle:
            existing = {row["image_path"]: row for row in csv.DictReader(handle)}
    fields = (
        "image_path", "current_split", "source_group", "source_type", "source_url",
        "video_id", "person_id", "scene_id", "capture_session_id",
        "license_or_permission", "inference_basis", "metadata_verified",
        "verified_by", "notes",
    )
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            image_path = row["image_path"]
            inferred = infer_source_metadata(image_path)
            saved = existing.get(image_path, {})
            output_row = {
                "image_path": row["image_path"],
                "current_split": row["split"],
                "source_group": row["source_group"],
                "metadata_verified": "false",
            }
            for field in fields:
                if field in saved and saved[field]:
                    output_row[field] = saved[field]
                elif field in inferred:
                    output_row[field] = inferred[field]
            writer.writerow(output_row)
    return output


def create_source_group_template(source_metadata: Path) -> Path:
    """Create a shorter review sheet without treating inferred fields as verified."""
    output = ROOT / "data" / "source_group_review_template.csv"
    with source_metadata.open(encoding="utf-8-sig", newline="") as handle:
        image_rows = list(csv.DictReader(handle))

    grouped: dict[str, dict[str, object]] = {}
    for row in image_rows:
        group = row["source_group"]
        entry = grouped.setdefault(group, {
            "image_count": 0,
            "splits": set(),
            "sample_image_path": row["image_path"],
        })
        entry["image_count"] = int(entry["image_count"]) + 1
        entry["splits"].add(row["current_split"])
        for field in ("source_type", "source_url", "video_id", "inference_basis"):
            if row.get(field) and not entry.get(field):
                entry[field] = row[field]

    existing = {}
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as handle:
            existing = {row["source_group"]: row for row in csv.DictReader(handle)}

    fields = (
        "source_group", "image_count", "current_splits", "cross_split",
        "sample_image_path", "source_type", "source_url", "video_id", "person_id",
        "scene_id", "capture_session_id", "license_or_permission",
        "inference_basis", "metadata_verified", "verified_by", "notes",
    )
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group in sorted(grouped):
            entry = grouped[group]
            splits = sorted(entry["splits"])
            output_row = {
                "source_group": group,
                "image_count": entry["image_count"],
                "current_splits": ";".join(splits),
                "cross_split": str(len(splits) > 1).lower(),
                "sample_image_path": entry["sample_image_path"],
                "source_type": entry.get("source_type", ""),
                "source_url": entry.get("source_url", ""),
                "video_id": entry.get("video_id", ""),
                "inference_basis": entry.get("inference_basis", ""),
                "metadata_verified": "false",
            }
            saved = existing.get(group, {})
            for field in fields:
                if field in saved and saved[field]:
                    output_row[field] = saved[field]
            writer.writerow(output_row)
    return output


def create_video_template() -> Path:
    output = ROOT / "data" / "video_event_annotations_template.csv"
    fields = (
        "video_path", "duration_s", "fps", "frame_count", "event_id", "event_type",
        "onset_s", "offset_s", "subject_id", "scene_id", "annotation_status",
        "annotator", "notes",
    )
    videos = sorted((ROOT / "data").rglob("*.mp4"))
    existing: dict[str, list[dict[str, str]]] = {}
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                existing.setdefault(row["video_path"], []).append(row)

    try:
        import cv2
    except ImportError:
        cv2 = None

    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for video in videos:
            relative_path = video.relative_to(ROOT).as_posix()
            probe = {}
            if cv2 is not None:
                capture = cv2.VideoCapture(str(video))
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                capture.release()
                probe = {
                    "fps": f"{fps:.6f}" if fps > 0 else "",
                    "frame_count": str(frame_count) if frame_count > 0 else "",
                    "duration_s": f"{frame_count / fps:.6f}" if fps > 0 and frame_count > 0 else "",
                }

            saved_rows = existing.get(relative_path) or [{
                "video_path": relative_path,
                "annotation_status": "unreviewed",
            }]
            for saved in saved_rows:
                output_row = {field: saved.get(field, "") for field in fields}
                output_row["video_path"] = relative_path
                for field, value in probe.items():
                    if not output_row[field]:
                        output_row[field] = value
                writer.writerow(output_row)
    return output


if __name__ == "__main__":
    source_template = create_source_template()
    print(source_template)
    print(create_source_group_template(source_template))
    print(create_video_template())
