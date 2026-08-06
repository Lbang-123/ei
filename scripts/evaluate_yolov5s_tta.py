#!/usr/bin/env python3
"""Evaluate the five existing YOLOv5s checkpoints with test-time augmentation."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUNS = ROOT / "runs" / "paper_experiments_v2"
OUTPUT = ROOT / "runs" / "metric_boost" / "yolov5s_tta_summary.json"


def main() -> None:
    from val import run as validate

    data = ROOT / "data" / "drowning_clean.yaml"
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    names = config["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]

    rows = []
    for seed in range(5):
        run_dir = RUNS / f"yolov5s_default_seed{seed}"
        weights = run_dir / "weights" / "best.pt"
        base = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
        results, maps, times = validate(
            data=str(data),
            weights=str(weights),
            batch_size=16,
            imgsz=640,
            task="test",
            device="0",
            workers=2,
            augment=True,
            verbose=False,
            plots=False,
            project=ROOT / "runs" / "metric_boost" / "tta_eval",
            name=f"seed{seed}",
            exist_ok=True,
        )
        row = {
            "seed": seed,
            "precision": float(results[0]),
            "recall": float(results[1]),
            "map50": float(results[2]),
            "map50_95": float(results[3]),
            "base_map50_95": float(base["map50_95"]),
            "map50_95_gain": float(results[3]) - float(base["map50_95"]),
            "per_class_map50_95": {
                str(name): float(value) for name, value in zip(names, maps)
            },
            "inference_ms_per_image": float(times[1]),
        }
        rows.append(row)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(json.dumps(row, indent=2), flush=True)

    metrics = ("precision", "recall", "map50", "map50_95", "map50_95_gain")
    aggregate = {
        key: {
            "mean": statistics.fmean(float(row[key]) for row in rows),
            "sd": statistics.stdev(float(row[key]) for row in rows),
        }
        for key in metrics
    }
    per_class = {}
    for name in names:
        values = [float(row["per_class_map50_95"][str(name)]) for row in rows]
        per_class[str(name)] = {
            "mean": statistics.fmean(values),
            "sd": statistics.stdev(values),
        }
    payload = {"rows": rows, "aggregate": aggregate, "per_class": per_class}
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
