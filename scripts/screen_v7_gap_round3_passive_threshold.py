"""Screen passive thresholds for the best round-3 checkpoint using val only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from summarize_v7_fixed_comparison import fixed_threshold_metrics


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "drowning_v7_gap_round3_passive_threshold_screen"
LABELS = ROOT / "datasets" / "drowning_10k_multisource_v7" / "labels" / "val"
PREDICTIONS = ROOT / "runs" / "drowning_v7_gap_round3_val_screen" / "epoch0_val" / "labels"
BASELINE_SUMMARY = ROOT / "reports" / "drowning_v7_fixed_comparison_20260727" / "summary.json"
CANDIDATE_SUMMARY = ROOT / "reports" / "drowning_v7_gap_round3_val_screen" / "summary.json"


def main() -> None:
    if REPORT.exists():
        raise FileExistsError("Gap round-3 threshold screen exists; refusing to overwrite")
    REPORT.mkdir(parents=True)
    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["results"]["v6"]["val"]
    candidate = json.loads(CANDIDATE_SUMMARY.read_text(encoding="utf-8"))["candidates"]["epoch0"]
    baseline_passive = baseline["fixed_conf_0_25"]["per_class"]["passive_drowning"]
    baseline_fp = baseline["fixed_conf_0_25"]["overall"]["fp"]
    map_delta = candidate["yolo"]["all"]["map50"] - baseline["yolo"]["all"]["map50"]
    rows = []
    for threshold in np.arange(0.25, 0.009, -0.005):
        threshold = float(round(threshold, 3))
        fixed = fixed_threshold_metrics(
            LABELS, PREDICTIONS, class_thresholds={0: 0.25, 1: threshold, 2: 0.25}
        )
        passive = fixed["per_class"]["passive_drowning"]
        recall_delta = passive["recall"] - baseline_passive["recall"]
        fp_delta = fixed["overall"]["fp"] - baseline_fp
        rows.append(
            {
                "passive_threshold": threshold,
                "passive_tp": passive["tp"],
                "passive_fp": passive["fp"],
                "passive_recall": passive["recall"],
                "passive_recall_delta": recall_delta,
                "total_fp": fixed["overall"]["fp"],
                "total_fp_delta": fp_delta,
                "overall_map50_delta": map_delta,
                "recall_gate": recall_delta >= 0.03,
                "fp_gate": fp_delta <= 5,
                "map_gate": map_delta >= 0.0,
            }
        )
    latent_gain = [row for row in rows if row["passive_tp"] >= baseline_passive["tp"] + 2]
    summary = {
        "status": "VAL_ONLY_GAP_ROUND3_PASSIVE_THRESHOLD_SCREEN_COMPLETE",
        "model": "round3_epoch0",
        "baseline_passive_tp": baseline_passive["tp"],
        "baseline_total_fp": baseline_fp,
        "candidate_map50_delta": map_delta,
        "highest_threshold_with_two_extra_passive_tp": latent_gain[0] if latent_gain else None,
        "test_external_or_locked_accessed": False,
    }
    with (REPORT / "threshold_curve.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
