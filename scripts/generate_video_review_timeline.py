"""Generate timestamped contact sheets by decoding a complete video sequentially."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "output_prefix",
        type=Path,
        help="Prefix for numbered JPEG sheets and the JSON sidecar",
    )
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=240)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    return parser.parse_args()


def resolve_input(path: Path) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    resolved = candidate.resolve()
    resolved.relative_to(ROOT.resolve())
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def resolve_output(path: Path) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    resolved = candidate.resolve()
    resolved.relative_to(ROOT.resolve())
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def timestamp_text(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def prepare_thumbnail(
    frame: np.ndarray,
    width: int,
    height: int,
    timestamp_s: float,
    frame_index: int,
) -> np.ndarray:
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    label_height = 28
    tile = np.zeros((height + label_height, width, 3), dtype=np.uint8)
    tile[:height] = resized
    label = f"{timestamp_text(timestamp_s)}  frame {frame_index}"
    cv2.putText(
        tile,
        label,
        (6, height + 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def write_sheet(
    prefix: Path,
    sheet_number: int,
    thumbnails: list[np.ndarray],
    columns: int,
    rows: int,
    quality: int,
) -> Path:
    tile_height, tile_width = thumbnails[0].shape[:2]
    canvas = np.zeros((rows * tile_height, columns * tile_width, 3), dtype=np.uint8)
    for index, thumbnail in enumerate(thumbnails):
        row, column = divmod(index, columns)
        y0 = row * tile_height
        x0 = column * tile_width
        canvas[y0 : y0 + tile_height, x0 : x0 + tile_width] = thumbnail
    path = prefix.parent / f"{prefix.name}_{sheet_number:03d}.jpg"
    ok = cv2.imwrite(
        str(path),
        canvas,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not ok:
        raise OSError(f"failed to write {path}")
    return path


def main() -> int:
    args = parse_args()
    if args.interval_seconds <= 0:
        raise ValueError("--interval-seconds must be positive")
    if args.columns <= 0 or args.rows <= 0 or args.thumb_width <= 0:
        raise ValueError("sheet dimensions must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")

    input_path = resolve_input(args.input)
    output_prefix = resolve_output(args.output_prefix)
    sidecar_path = output_prefix.parent / f"{output_prefix.name}.json"
    existing = list(output_prefix.parent.glob(f"{output_prefix.name}_*.jpg"))
    if existing or sidecar_path.exists():
        raise FileExistsError(
            f"output already exists for prefix {output_prefix}; remove it explicitly"
        )

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"could not open {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    source_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    source_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if fps <= 0 or frame_count <= 0 or source_width <= 0 or source_height <= 0:
        capture.release()
        raise ValueError("video metadata contains a non-positive value")

    duration_s = frame_count / fps
    target_count = max(1, int(math.ceil(duration_s / args.interval_seconds)))
    target_indices = sorted(
        {
            min(frame_count - 1, int(round(i * args.interval_seconds * fps)))
            for i in range(target_count)
        }
    )
    thumb_height = max(1, int(round(args.thumb_width * source_height / source_width)))
    per_sheet = args.columns * args.rows
    target_position = 0
    frame_index = 0
    thumbnails: list[np.ndarray] = []
    samples: list[dict[str, object]] = []
    sheets: list[str] = []

    while target_position < len(target_indices):
        ok, frame = capture.read()
        if not ok:
            break
        target_index = target_indices[target_position]
        if frame_index == target_index:
            timestamp_s = frame_index / fps
            thumbnails.append(
                prepare_thumbnail(
                    frame,
                    args.thumb_width,
                    thumb_height,
                    timestamp_s,
                    frame_index,
                )
            )
            samples.append(
                {
                    "sample_number": len(samples) + 1,
                    "frame_index": frame_index,
                    "timestamp_s": round(timestamp_s, 6),
                }
            )
            target_position += 1
            if len(thumbnails) == per_sheet:
                sheet = write_sheet(
                    output_prefix,
                    len(sheets) + 1,
                    thumbnails,
                    args.columns,
                    args.rows,
                    args.jpeg_quality,
                )
                sheets.append(sheet.relative_to(ROOT).as_posix())
                thumbnails = []
        frame_index += 1
    capture.release()

    if target_position != len(target_indices):
        raise RuntimeError(
            f"decoded {frame_index} frames but reached only "
            f"{target_position}/{len(target_indices)} targets"
        )
    if thumbnails:
        sheet = write_sheet(
            output_prefix,
            len(sheets) + 1,
            thumbnails,
            args.columns,
            args.rows,
            args.jpeg_quality,
        )
        sheets.append(sheet.relative_to(ROOT).as_posix())

    report = {
        "input": input_path.relative_to(ROOT).as_posix(),
        "method": "sequential full-video decode with fixed frame-index sampling",
        "source_fps": fps,
        "source_frame_count": frame_count,
        "source_duration_from_frames_s": round(duration_s, 6),
        "interval_seconds": args.interval_seconds,
        "sample_count": len(samples),
        "sheet_count": len(sheets),
        "columns": args.columns,
        "rows": args.rows,
        "thumb_width": args.thumb_width,
        "thumb_height": thumb_height,
        "sheets": sheets,
        "samples": samples,
        "interpretation_limit": (
            "A sampled timeline is review evidence, not proof that an event is absent."
        ),
    }
    sidecar_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
