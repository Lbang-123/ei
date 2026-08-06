"""Apply the fixed val gates to round-3 fine-tune checkpoints."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from summarize_v7_fixed_comparison import fixed_threshold_metrics, log_metrics


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "drowning_v7_gap_round3_val_screen"
RUN_ROOT = ROOT / "runs" / "drowning_v7_gap_round3_val_screen"
BASELINE = ROOT / "reports" / "drowning_v7_fixed_comparison_20260727" / "summary.json"
LABELS = ROOT / "datasets" / "drowning_10k_multisource_v7" / "labels" / "val"
CHECKPOINTS = ("epoch0", "epoch1")


def main() -> None:
    status = REPORT / "status.txt"
    if not status.is_file() or "BOTH GAP ROUND-3 VAL CHECKPOINTS COMPLETE" not in status.read_text(
        encoding="utf-8-sig"
    ):
        raise RuntimeError("Gap round-3 val screen is incomplete")
    output = REPORT / "summary.json"
    output_csv = REPORT / "machine_metrics.csv"
    if output.exists() or output_csv.exists():
        raise FileExistsError("Gap round-3 summary exists; refusing to overwrite")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))["results"]["v6"]["val"]
    baseline_map = baseline["yolo"]["all"]["map50"]
    baseline_passive = baseline["fixed_conf_0_25"]["per_class"]["passive_drowning"]
    baseline_fp = baseline["fixed_conf_0_25"]["overall"]["fp"]

    candidates = {}
    rows = []
    for name in CHECKPOINTS:
        run_name = f"{name}_val"
        yolo = log_metrics(REPORT / f"{run_name}.log")
        fixed = fixed_threshold_metrics(LABELS, RUN_ROOT / run_name / "labels")
        passive = fixed["per_class"]["passive_drowning"]
        deltas = {
            "overall_map50": yolo["all"]["map50"] - baseline_map,
            "passive_recall_at_conf_0_25": passive["recall"] - baseline_passive["recall"],
            "total_false_positives_at_conf_0_25": fixed["overall"]["fp"] - baseline_fp,
        }
        gates = {
            "passive_recall_gain_at_least_0_03": deltas["passive_recall_at_conf_0_25"] >= 0.03,
            "overall_map50_non_decrease": deltas["overall_map50"] >= 0.0,
            "false_positives_not_materially_increased": deltas["total_false_positives_at_conf_0_25"] <= 5,
        }
        gates["all_three_pass"] = all(gates.values())
        candidates[name] = {
            "yolo": yolo,
            "fixed_conf_0_25": fixed,
            "deltas_from_v6": deltas,
            "gates": gates,
        }
        rows.append(
            {
                "checkpoint": name,
                "map50": yolo["all"]["map50"],
                "passive_tp": passive["tp"],
                "passive_recall_at_0_25": passive["recall"],
                "total_fp": fixed["overall"]["fp"],
                **deltas,
                **gates,
            }
        )
    passing = [name for name, item in candidates.items() if item["gates"]["all_three_pass"]]
    summary = {
        "status": "GAP_ROUND3_VAL_SCREEN_COMPLETE",
        "baseline": {
            "map50": baseline_map,
            "passive_tp": baseline_passive["tp"],
            "passive_recall_at_conf_0_25": baseline_passive["recall"],
            "total_fp": baseline_fp,
        },
        "candidates": candidates,
        "passing_candidates": passing,
        "selection": passing[0] if passing else None,
        "test_or_locked_accessed": False,
    }
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"baseline": summary["baseline"], "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
