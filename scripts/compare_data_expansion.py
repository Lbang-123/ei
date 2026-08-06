#!/usr/bin/env python3
"""Compare the controlled data-expansion run with its matched baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "runs" / "paper_experiments_v2" / "yolov5s_default_seed0" / "test_metrics.json",
    )
    parser.add_argument(
        "--expanded",
        type=Path,
        default=ROOT / "runs" / "data_expansion_v3_session_strict_100e" / "yolov5s_default_seed0" / "test_metrics.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "data_expansion_v1_comparison.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = json.loads(args.baseline.resolve().read_text(encoding="utf-8"))
    expanded = json.loads(args.expanded.resolve().read_text(encoding="utf-8"))
    metrics = ("precision", "recall", "map50", "map50_95")
    comparison = {
        "design": {
            "changed_factor": "training data only",
            "canonical_train_images": 929,
            "expanded_train_images": 1182,
            "external_selected_images": 253,
            "validation_images_unchanged": 183,
            "test_images_unchanged": 197,
            "seed": 0,
        },
        "overall": {
            metric: {
                "baseline": baseline[metric],
                "expanded": expanded[metric],
                "absolute_change": expanded[metric] - baseline[metric],
                "relative_change_percent": (
                    (expanded[metric] - baseline[metric]) / baseline[metric] * 100
                    if baseline[metric] else None
                ),
            }
            for metric in metrics
        },
        "per_class_map50_95": {},
    }
    for class_name, base_value in baseline["per_class_map50_95"].items():
        new_value = expanded["per_class_map50_95"][class_name]
        comparison["per_class_map50_95"][class_name] = {
            "baseline": base_value,
            "expanded": new_value,
            "absolute_change": new_value - base_value,
            "relative_change_percent": (new_value - base_value) / base_value * 100 if base_value else None,
        }
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
