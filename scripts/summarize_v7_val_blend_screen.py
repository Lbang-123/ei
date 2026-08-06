"""Apply the predeclared val-only gates to v6-v7 interpolation candidates."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from summarize_v7_fixed_comparison import fixed_threshold_metrics, log_metrics


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "drowning_v7_val_blend_screen"
RUN_ROOT = ROOT / "runs" / "drowning_v7_val_blend_screen"
BASELINE_SUMMARY = (
    ROOT / "reports" / "drowning_v7_fixed_comparison_20260727" / "summary.json"
)
LABELS = ROOT / "datasets" / "drowning_10k_multisource_v7" / "labels" / "val"
ALPHAS = ("0_25", "0_50", "0_75")


def main() -> None:
    status = REPORT / "status.txt"
    if not status.is_file() or "ALL THREE VAL BLENDS COMPLETE" not in status.read_text(
        encoding="utf-8-sig"
    ):
        raise RuntimeError("Blend screen is incomplete")
    output = REPORT / "summary.json"
    output_csv = REPORT / "machine_metrics.csv"
    if output.exists() or output_csv.exists():
        raise FileExistsError("Screen summary already exists; refusing to overwrite")

    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["results"]["v6"]["val"]
    baseline_map50 = baseline["yolo"]["all"]["map50"]
    baseline_passive = baseline["fixed_conf_0_25"]["per_class"]["passive_drowning"]
    baseline_fp = baseline["fixed_conf_0_25"]["overall"]["fp"]

    candidates = {}
    rows = []
    for tag in ALPHAS:
        name = f"alpha_{tag}_val"
        yolo = log_metrics(REPORT / f"{name}.log")
        fixed = fixed_threshold_metrics(LABELS, RUN_ROOT / name / "labels")
        passive = fixed["per_class"]["passive_drowning"]
        deltas = {
            "overall_map50": yolo["all"]["map50"] - baseline_map50,
            "passive_recall_at_conf_0_25": passive["recall"] - baseline_passive["recall"],
            "total_false_positives_at_conf_0_25": fixed["overall"]["fp"] - baseline_fp,
        }
        gates = {
            "passive_recall_gain_at_least_0_03": deltas["passive_recall_at_conf_0_25"] >= 0.03,
            "overall_map50_non_decrease": deltas["overall_map50"] >= 0.0,
            "false_positives_not_materially_increased": deltas[
                "total_false_positives_at_conf_0_25"
            ] <= 5,
        }
        gates["all_three_pass"] = all(gates.values())
        candidates[tag] = {
            "yolo": yolo,
            "fixed_conf_0_25": fixed,
            "deltas_from_v6": deltas,
            "gates": gates,
        }
        rows.append(
            {
                "alpha": tag.replace("_", "."),
                "map50": yolo["all"]["map50"],
                "passive_tp": passive["tp"],
                "passive_fp": passive["fp"],
                "passive_recall_at_0_25": passive["recall"],
                "total_fp": fixed["overall"]["fp"],
                **deltas,
                **gates,
            }
        )

    passed = [tag for tag, value in candidates.items() if value["gates"]["all_three_pass"]]
    summary = {
        "status": "VAL_BLEND_SCREEN_COMPLETE",
        "baseline": {
            "map50": baseline_map50,
            "passive_recall_at_conf_0_25": baseline_passive["recall"],
            "total_false_positives_at_conf_0_25": baseline_fp,
        },
        "candidates": candidates,
        "passing_candidates": passed,
        "selection": passed[0] if passed else None,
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
