"""Summarize V7 predictions on new public-video review frames.

Predictions are used only to prioritize semantic review.  They are never
treated as ground-truth labels, and this script does not modify a dataset split.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "drowning_v8_crowded_pool_candidate_inference" / "v7_sparse98"
LABELS = RUN / "labels"
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "crowded_pool_v7_candidate_inference_v1"
)
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
TOP_PASSIVE_FRAMES = 16


def video_id(stem: str) -> str:
    return stem.rsplit("_t", 1)[0]


def timestamp(stem: str) -> float:
    return float(stem.rsplit("_t", 1)[1])


def make_sheet(rows: list[dict[str, object]], target: Path) -> None:
    columns = 4
    thumb_w, thumb_h, caption_h = 384, 216, 38
    row_count = (len(rows) + columns - 1) // columns
    canvas = Image.new(
        "RGB", (columns * thumb_w, row_count * (thumb_h + caption_h)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        annotated = RUN / f"{row['stem']}.jpg"
        with Image.open(annotated).convert("RGB") as source:
            source.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            left = (index % columns) * thumb_w
            top = (index // columns) * (thumb_h + caption_h)
            x = left + (thumb_w - source.width) // 2
            y = top + (thumb_h - source.height) // 2
            canvas.paste(source, (x, y))
        draw.text(
            (left + 6, top + thumb_h + 4),
            f"{row['stem']}  max passive={float(row['max_passive_conf']):.3f}",
            fill="black",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=94)


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing existing report: {REPORT}")
    if not LABELS.is_dir():
        raise FileNotFoundError(LABELS)
    REPORT.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    for label in sorted(LABELS.glob("*.txt")):
        stem = label.stem
        for line_index, line in enumerate(label.read_text().splitlines()):
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Unexpected prediction row in {label}: {line}")
            class_id, x, y, width, height, confidence = parts
            class_number = int(class_id)
            rows.append(
                {
                    "stem": stem,
                    "video_id": video_id(stem),
                    "timestamp_s": timestamp(stem),
                    "prediction_index": line_index,
                    "class_id": class_number,
                    "class_name": CLASS_NAMES[class_number],
                    "confidence": float(confidence),
                    "x_center_norm": float(x),
                    "y_center_norm": float(y),
                    "width_norm": float(width),
                    "height_norm": float(height),
                    "area_norm": float(width) * float(height),
                    "ground_truth_status": "unlabeled_requires_temporal_review",
                    "eligible_for_training": False,
                }
            )

    with (REPORT / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    per_class = Counter(row["class_name"] for row in rows)
    per_video_class: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        per_video_class[str(row["video_id"])][str(row["class_name"])] += 1

    passive_by_frame: dict[str, float] = {}
    for row in rows:
        if row["class_id"] == 1:
            stem = str(row["stem"])
            passive_by_frame[stem] = max(
                passive_by_frame.get(stem, 0.0), float(row["confidence"])
            )
    top_passive = [
        {
            "stem": stem,
            "video_id": video_id(stem),
            "timestamp_s": timestamp(stem),
            "max_passive_conf": confidence,
            "review_status": "candidate_only_not_ground_truth",
        }
        for stem, confidence in sorted(
            passive_by_frame.items(), key=lambda item: item[1], reverse=True
        )[:TOP_PASSIVE_FRAMES]
    ]
    make_sheet(top_passive, REPORT / "top_passive_candidate_sheet.jpg")

    summary = {
        "status": "V7_CANDIDATE_INFERENCE_SUMMARIZED_NOT_GROUND_TRUTH",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "98 newly acquired public-video sparse review frames only",
        "weights": "runs/drowning_v7_final/weights/balanced_alpha_0.35_seed0.pt",
        "confidence_floor": 0.05,
        "prediction_instances": len(rows),
        "prediction_instances_by_class": dict(sorted(per_class.items())),
        "predictions_at_or_above_0_25": {
            CLASS_NAMES[class_id]: sum(
                row["class_id"] == class_id and row["confidence"] >= 0.25
                for row in rows
            )
            for class_id in CLASS_NAMES
        },
        "predictions_at_or_above_0_50": {
            CLASS_NAMES[class_id]: sum(
                row["class_id"] == class_id and row["confidence"] >= 0.50
                for row in rows
            )
            for class_id in CLASS_NAMES
        },
        "prediction_instances_by_video_and_class": {
            key: dict(sorted(value.items()))
            for key, value in sorted(per_video_class.items())
        },
        "top_passive_candidate_frames": top_passive,
        "automatic_ground_truth_labels_created": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
        "interpretation": "model outputs prioritize review; event semantics and temporal evidence determine any final label",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
