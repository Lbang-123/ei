"""Screen sampled video frames against the audited image dataset with dHash."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--media-manifest",
        type=Path,
        default=ROOT / "data" / "video_candidates" / "media_manifest.csv",
    )
    parser.add_argument(
        "--image-manifest",
        type=Path,
        default=ROOT / "reports" / "data_audit_clean" / "image_manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "video_candidates",
    )
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--threshold", type=int, default=6)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def difference_hash(image: Image.Image) -> int:
    grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    if hasattr(grayscale, "get_flattened_data"):
        pixels = list(grayscale.get_flattened_data())
    else:  # Pillow < 12 compatibility
        pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            value = (value << 1) | int(
                pixels[offset + col] > pixels[offset + col + 1]
            )
    return value


def sampled_indices(frame_count: int, sample_count: int) -> list[int]:
    count = min(frame_count, sample_count)
    if count <= 0:
        return []
    return sorted(
        {
            min(frame_count - 1, int((index + 0.5) * frame_count / count))
            for index in range(count)
        }
    )


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    if not 0 <= args.threshold <= 64:
        raise ValueError("--threshold must be between 0 and 64")

    media_rows = read_csv(args.media_manifest)
    image_rows = [
        row
        for row in read_csv(args.image_manifest)
        if row.get("dhash", "").strip()
    ]
    reference_hashes = [int(row["dhash"], 16) for row in image_rows]
    sample_rows: list[dict[str, object]] = []
    near_rows: list[dict[str, object]] = []
    errors: list[str] = []

    for media in media_rows:
        candidate_id = media.get("candidate_id", "").strip()
        relative_path = media.get("relative_path", "").strip()
        path = (ROOT / relative_path).resolve()
        try:
            path.relative_to(ROOT.resolve())
        except ValueError:
            errors.append(f"path_outside_workspace:{candidate_id}:{relative_path}")
            continue
        if not path.is_file():
            errors.append(f"missing_video:{candidate_id}:{relative_path}")
            continue

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            errors.append(f"open_failed:{candidate_id}:{relative_path}")
            continue
        actual_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if actual_frames <= 0:
            capture.release()
            errors.append(f"invalid_frame_count:{candidate_id}:{actual_frames}")
            continue

        for frame_index in sampled_indices(actual_frames, args.samples):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                errors.append(f"frame_read_failed:{candidate_id}:{frame_index}")
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_hash = difference_hash(Image.fromarray(rgb))
            distances = [
                (frame_hash ^ reference_hash).bit_count()
                for reference_hash in reference_hashes
            ]
            nearest_index = min(range(len(distances)), key=distances.__getitem__)
            minimum = distances[nearest_index]
            nearest = image_rows[nearest_index]
            sample = {
                "candidate_id": candidate_id,
                "relative_path": relative_path,
                "frame_index": frame_index,
                "timestamp_s": f"{frame_index / fps:.6f}" if fps > 0 else "",
                "dhash": f"{frame_hash:016x}",
                "minimum_distance": minimum,
                "nearest_split": nearest.get("split", ""),
                "nearest_image": nearest.get("image_path", ""),
            }
            sample_rows.append(sample)
            if minimum <= args.threshold:
                near_rows.append(sample.copy())
        capture.release()

    fields = [
        "candidate_id",
        "relative_path",
        "frame_index",
        "timestamp_s",
        "dhash",
        "minimum_distance",
        "nearest_split",
        "nearest_image",
    ]
    write_csv(args.output_dir / "sampled_frame_matches.csv", fields, sample_rows)
    write_csv(args.output_dir / "near_duplicate_candidates.csv", fields, near_rows)

    summary = {
        "status": "fail" if errors else "pass",
        "method": "64-bit difference hash; same implementation as audit_dataset.py",
        "reference_images": len(image_rows),
        "requested_samples_per_video": args.samples,
        "videos_screened": len({row["candidate_id"] for row in sample_rows}),
        "sampled_frames": len(sample_rows),
        "near_duplicate_threshold": args.threshold,
        "near_duplicate_candidates": len(near_rows),
        "minimum_observed_distance": (
            min(int(row["minimum_distance"]) for row in sample_rows)
            if sample_rows
            else None
        ),
        "interpretation_limit": (
            "No near-hash match does not prove video, person, or scene independence."
        ),
        "errors": sorted(errors),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "near_duplicate_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
