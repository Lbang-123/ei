"""Screen passive-class operating thresholds using val predictions only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from summarize_v7_fixed_comparison import fixed_threshold_metrics


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "drowning_v7_passive_threshold_screen"
LABELS = ROOT / "datasets" / "drowning_10k_multisource_v7" / "labels" / "val"
PREDICTIONS = (
    ROOT
    / "runs"
    / "drowning_v7_val_blend_screen"
    / "alpha_0_75_val"
    / "labels"
)
BASELINE_SUMMARY = (
    ROOT / "reports" / "drowning_v7_fixed_comparison_20260727" / "summary.json"
)
BLEND_SUMMARY = ROOT / "reports" / "drowning_v7_val_blend_screen" / "summary.json"


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    output = REPORT / "summary.json"
    output_csv = REPORT / "threshold_curve.csv"
    if output.exists() or output_csv.exists():
        raise FileExistsError("Threshold screen already exists; refusing to overwrite")

    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["results"]["v6"]["val"]
    blend = json.loads(BLEND_SUMMARY.read_text(encoding="utf-8"))["candidates"]["0_75"]
    baseline_passive = baseline["fixed_conf_0_25"]["per_class"]["passive_drowning"]
    baseline_total_fp = baseline["fixed_conf_0_25"]["overall"]["fp"]
    map50_delta = blend["yolo"]["all"]["map50"] - baseline["yolo"]["all"]["map50"]

    rows = []
    for threshold in np.arange(0.245, 0.099, -0.005):
        fixed = fixed_threshold_metrics(
            LABELS,
            PREDICTIONS,
            class_thresholds={0: 0.25, 1: float(round(threshold, 3)), 2: 0.25},
        )
        passive = fixed["per_class"]["passive_drowning"]
        recall_delta = passive["recall"] - baseline_passive["recall"]
        fp_delta = fixed["overall"]["fp"] - baseline_total_fp
        row = {
            "passive_threshold": float(round(threshold, 3)),
            "passive_tp": passive["tp"],
            "passive_fp": passive["fp"],
            "passive_fn": passive["fn"],
            "passive_precision": passive["precision"],
            "passive_recall": passive["recall"],
            "passive_recall_delta": recall_delta,
            "total_fp": fixed["overall"]["fp"],
            "total_fp_delta": fp_delta,
            "overall_map50_delta": map50_delta,
            "recall_gate": recall_delta >= 0.03,
            "map50_gate": map50_delta >= 0.0,
            "fp_gate": fp_delta <= 5,
        }
        row["all_three_pass"] = row["recall_gate"] and row["map50_gate"] and row["fp_gate"]
        rows.append(row)

    passing = [row for row in rows if row["all_three_pass"]]
    selection = max(passing, key=lambda row: row["passive_threshold"]) if passing else None
    summary = {
        "status": "VAL_ONLY_PASSIVE_THRESHOLD_SCREEN_COMPLETE",
        "model": "v6_to_v7_alpha_0.75",
        "active_and_swimming_threshold": 0.25,
        "baseline": {
            "passive_recall": baseline_passive["recall"],
            "total_fp": baseline_total_fp,
            "map50": baseline["yolo"]["all"]["map50"],
        },
        "candidate_map50": blend["yolo"]["all"]["map50"],
        "passing_thresholds": [row["passive_threshold"] for row in passing],
        "selection": selection,
        "test_external_or_locked_accessed": False,
    }
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
