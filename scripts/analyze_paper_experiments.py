#!/usr/bin/env python3
"""Audit paper experiment outputs and create an objective statistical report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("precision", "recall", "map50", "map50_95")
VALIDATION_COLUMNS = {
    "val_precision": "metrics/precision",
    "val_recall": "metrics/recall",
    "val_map50": "metrics/mAP_0.5",
    "val_map50_95": "metrics/mAP_0.5:0.95",
}
CLASS_NAMES = {"active_drowning", "passive_drowning", "swimming"}
LABELS = {
    "yolov5n_default": "YOLOv5n",
    "yolov5n_ota": "YOLOv5n + dynamic-k/Focal-EIoU",
    "batnet_cam_default": "BATNet-CAM",
    "batnet_ota": "CAM + dynamic-k/Focal-EIoU",
    "batnet_bifpn_cam_ota": "BiFPN + CAM + dynamic-k/Focal-EIoU",
    "yolov5s_default": "YOLOv5s",
}
EXPECTED_CONFIG = {
    "yolov5n_default": ("models/yolov5n.yaml", "weights/yolov5n.pt", "yolov5"),
    "yolov5n_ota": ("models/yolov5n.yaml", "weights/yolov5n.pt", "ota"),
    "batnet_cam_default": ("models/BATNet.yaml", "weights/yolov5n.pt", "yolov5"),
    "batnet_ota": ("models/BATNet.yaml", "weights/yolov5n.pt", "ota"),
    "batnet_bifpn_cam_ota": ("models/BATNet_BiFPN_CAM.yaml", "weights/yolov5n.pt", "ota"),
    "yolov5s_default": ("models/yolov5s.yaml", "weights/yolov5s.pt", "yolov5"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "paper_experiments_v2")
    parser.add_argument("--baseline", default="yolov5n_default")
    parser.add_argument("--candidate", default="batnet_cam_default")
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--expected-epochs", type=int, default=100)
    parser.add_argument("--expected-imgsz", type=int, default=640)
    parser.add_argument("--expected-batch-size", type=int, default=16)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def interval(values: list[float]) -> dict[str, float | int]:
    n = len(values)
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    margin = stats.t.ppf(0.975, n - 1) * std / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std,
            "ci95_low": mean - margin, "ci95_high": mean + margin}


def load_rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("seed", "epochs", "imgsz", "batch_size", "best_epoch"):
            row[key] = int(row[key])
        for metric in (*METRICS, *VALIDATION_COLUMNS, "val_fitness"):
            row[metric] = float(row[metric])
    return rows


def exact_sign_flip_pvalue(differences: list[float]) -> float:
    """Return the two-sided exact randomization p-value under sign symmetry."""
    observed = abs(statistics.fmean(differences))
    permuted = [
        abs(statistics.fmean(sign * value for sign, value in zip(signs, differences)))
        for signs in itertools.product((-1.0, 1.0), repeat=len(differences))
    ]
    return sum(value >= observed - 1e-15 for value in permuted) / len(permuted)


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    total = len(ordered)
    for index, metric in enumerate(ordered):
        running_max = max(running_max, (total - index) * pvalues[metric])
        adjusted[metric] = min(1.0, running_max)
    return adjusted


def audit_inputs(project: Path, summary_path: Path, rows: list[dict[str, object]],
                 args: argparse.Namespace) -> dict[str, object]:
    errors: list[str] = []
    expected_seeds = sorted(set(args.expected_seeds))
    keys = [(str(row["experiment"]), int(row["seed"])) for row in rows]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        errors.append(f"duplicate experiment/seed rows: {duplicates}")

    actual_experiments = {str(row["experiment"]) for row in rows}
    expected_experiments = set(EXPECTED_CONFIG)
    if actual_experiments != expected_experiments:
        errors.append(f"experiment set mismatch: expected {sorted(expected_experiments)}, "
                      f"found {sorted(actual_experiments)}")

    completed_runs = 0
    verified_metric_files = 0
    metric_hashes: dict[str, str] = {}
    for experiment in sorted(expected_experiments):
        experiment_rows = [row for row in rows if row["experiment"] == experiment]
        seeds = sorted(int(row["seed"]) for row in experiment_rows)
        if seeds != expected_seeds:
            errors.append(f"{experiment}: expected seeds {expected_seeds}, found {seeds}")
        expected_cfg, expected_weights, expected_loss = EXPECTED_CONFIG[experiment]
        for row in experiment_rows:
            seed = int(row["seed"])
            run_name = f"{experiment}_seed{seed}"
            run_dir = project / run_name
            for field, expected in (("epochs", args.expected_epochs),
                                    ("imgsz", args.expected_imgsz),
                                    ("batch_size", args.expected_batch_size)):
                if int(row[field]) != expected:
                    errors.append(f"{run_name}: {field}={row[field]}, expected {expected}")
            for field, expected in (("cfg", expected_cfg), ("weights", expected_weights),
                                    ("loss", expected_loss)):
                if str(row[field]) != expected:
                    errors.append(f"{run_name}: {field}={row[field]!r}, expected {expected!r}")

            results_path = run_dir / "results.csv"
            best_path = run_dir / "weights" / "best.pt"
            metrics_path = run_dir / "test_metrics.json"
            if not results_path.is_file():
                errors.append(f"{run_name}: missing results.csv")
                continue
            with results_path.open(encoding="utf-8", newline="") as handle:
                training_rows = [
                    {str(key).strip(): str(value).strip() for key, value in item.items()}
                    for item in csv.DictReader(handle)
                ]
            if len(training_rows) != args.expected_epochs:
                errors.append(f"{run_name}: {len(training_rows)} training rows, "
                              f"expected {args.expected_epochs}")
            else:
                completed_runs += 1
            if not best_path.is_file():
                errors.append(f"{run_name}: missing weights/best.pt")
            if training_rows:
                def checkpoint_fitness(item: dict[str, str]) -> float:
                    return (0.1 * float(item["metrics/mAP_0.5"])
                            + 0.9 * float(item["metrics/mAP_0.5:0.95"]))

                selected = max(training_rows, key=checkpoint_fitness)
                selected_epoch_one_based = int(float(selected["epoch"])) + 1
                if selected_epoch_one_based != int(row["best_epoch"]):
                    errors.append(f"{run_name}: best_epoch={row['best_epoch']} does not match "
                                  f"1-based YOLOv5-fitness argmax epoch {selected_epoch_one_based}")
                expected_selection = "0.1*val_map50+0.9*val_map50_95"
                if str(row.get("checkpoint_selection")) != expected_selection:
                    errors.append(f"{run_name}: unexpected checkpoint selection metadata")
                if not math.isclose(float(row["val_fitness"]), checkpoint_fitness(selected),
                                    rel_tol=0.0, abs_tol=1e-12):
                    errors.append(f"{run_name}: val_fitness does not match selected epoch")
                for summary_key, results_key in VALIDATION_COLUMNS.items():
                    if not math.isclose(float(row[summary_key]), float(selected[results_key]),
                                        rel_tol=0.0, abs_tol=1e-12):
                        errors.append(f"{run_name}: {summary_key} does not match selected epoch")

            if not metrics_path.is_file():
                errors.append(f"{run_name}: missing test_metrics.json")
                continue
            metric_hashes[run_name] = sha256(metrics_path)
            test_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics_match = True
            for metric in METRICS:
                value = float(row[metric])
                stored = float(test_metrics[metric])
                if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                    errors.append(f"{run_name}: invalid {metric}={value}")
                    metrics_match = False
                if not math.isclose(value, stored, rel_tol=0.0, abs_tol=1e-12):
                    errors.append(f"{run_name}: {metric} differs between summary CSV and test JSON")
                    metrics_match = False
            class_metrics = test_metrics.get("per_class_map50_95", {})
            if set(class_metrics) != CLASS_NAMES:
                errors.append(f"{run_name}: unexpected per-class keys {sorted(class_metrics)}")
                metrics_match = False
            for class_name, value in class_metrics.items():
                if not (math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0):
                    errors.append(f"{run_name}: invalid per-class {class_name}={value}")
                    metrics_match = False
            if metrics_match:
                verified_metric_files += 1

    expected_row_count = len(expected_experiments) * len(expected_seeds)
    if len(rows) != expected_row_count:
        errors.append(f"expected {expected_row_count} summary rows, found {len(rows)}")
    if errors:
        raise ValueError("Experiment input audit failed:\n- " + "\n- ".join(errors))
    return {
        "status": "pass",
        "summary_rows": len(rows),
        "experiments": len(expected_experiments),
        "seeds": expected_seeds,
        "completed_training_runs": completed_runs,
        "verified_test_metric_files": verified_metric_files,
        "experiment_summary_sha256": sha256(summary_path),
        "test_metric_sha256_by_run": metric_hashes,
        "protocol": {
            "epochs": args.expected_epochs,
            "imgsz": args.expected_imgsz,
            "batch_size": args.expected_batch_size,
            "checkpoint_selection": "0.1*val_map50+0.9*val_map50_95",
        },
    }


def paired_analysis(rows: list[dict[str, object]], baseline: str,
                    candidate: str) -> dict[str, object]:
    by_experiment = {
        name: {int(row["seed"]): row for row in rows if row["experiment"] == name}
        for name in (baseline, candidate)
    }
    seeds = sorted(set(by_experiment[baseline]).intersection(by_experiment[candidate]))
    output: dict[str, object] = {
        "baseline": baseline, "candidate": candidate, "seeds": seeds, "metrics": {}
    }
    t_pvalues: dict[str, float] = {}
    for metric in METRICS:
        baseline_values = [float(by_experiment[baseline][seed][metric]) for seed in seeds]
        candidate_values = [float(by_experiment[candidate][seed][metric]) for seed in seeds]
        differences = [candidate_value - baseline_value
                       for baseline_value, candidate_value in zip(baseline_values, candidate_values)]
        test = stats.ttest_rel(candidate_values, baseline_values)
        pvalue = float(test.pvalue)
        output["metrics"][metric] = {
            "differences_by_seed": dict(zip(map(str, seeds), differences)),
            "difference_summary": interval(differences),
            "paired_t_statistic": float(test.statistic),
            "paired_t_pvalue_two_sided": pvalue,
            "exact_sign_flip_pvalue_two_sided": exact_sign_flip_pvalue(differences),
        }
        t_pvalues[metric] = pvalue
    for metric, value in holm_adjust(t_pvalues).items():
        output["metrics"][metric]["paired_t_pvalue_holm"] = value
    return output


def load_per_class(project: Path, experiment: str, seed: int) -> dict[str, float]:
    path = project / f"{experiment}_seed{seed}" / "test_metrics.json"
    values = json.loads(path.read_text(encoding="utf-8"))["per_class_map50_95"]
    return {class_name: float(value) for class_name, value in values.items()}


def per_class_summary(project: Path, rows: list[dict[str, object]]) -> dict[str, object]:
    values: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        metrics = load_per_class(project, str(row["experiment"]), int(row["seed"]))
        for class_name, value in metrics.items():
            values.setdefault(str(row["experiment"]), {}).setdefault(class_name, []).append(value)
    return {
        experiment: {class_name: interval(class_values)
                     for class_name, class_values in classes.items()}
        for experiment, classes in values.items()
    }


def per_class_paired_analysis(project: Path, rows: list[dict[str, object]],
                              baseline: str, candidate: str) -> dict[str, object]:
    baseline_seeds = {int(row["seed"]) for row in rows if row["experiment"] == baseline}
    candidate_seeds = {int(row["seed"]) for row in rows if row["experiment"] == candidate}
    seeds = sorted(baseline_seeds.intersection(candidate_seeds))
    baseline_values = {seed: load_per_class(project, baseline, seed) for seed in seeds}
    candidate_values = {seed: load_per_class(project, candidate, seed) for seed in seeds}
    output: dict[str, object] = {}
    t_pvalues: dict[str, float] = {}
    for class_name in sorted(CLASS_NAMES):
        baseline_class = [baseline_values[seed][class_name] for seed in seeds]
        candidate_class = [candidate_values[seed][class_name] for seed in seeds]
        differences = [candidate_value - baseline_value
                       for baseline_value, candidate_value in zip(baseline_class, candidate_class)]
        test = stats.ttest_rel(candidate_class, baseline_class)
        pvalue = float(test.pvalue)
        output[class_name] = {
            "baseline": interval(baseline_class),
            "candidate": interval(candidate_class),
            "differences_by_seed": dict(zip(map(str, seeds), differences)),
            "difference_summary": interval(differences),
            "paired_t_pvalue_two_sided": pvalue,
            "exact_sign_flip_pvalue_two_sided": exact_sign_flip_pvalue(differences),
        }
        t_pvalues[class_name] = pvalue
    for class_name, value in holm_adjust(t_pvalues).items():
        output[class_name]["paired_t_pvalue_holm"] = value
    return output


def markdown_report(summary: dict[str, object]) -> str:
    audit = summary["input_audit"]
    lines = [
        "# Exploratory Statistical Report",
        "",
        "> The current test split has already been inspected during model development. "
        "These results are exploratory, not a confirmatory evaluation on an untouched holdout.",
        "",
        "## Input Audit",
        "",
        f"PASS: {audit['summary_rows']} rows; {audit['experiments']} experiments; "
        f"seeds {', '.join(map(str, audit['seeds']))}; "
        f"{audit['completed_training_runs']} complete 100-epoch runs; "
        f"{audit['verified_test_metric_files']} test metric files matched exactly.",
        "Checkpoint selection: 0.1 * validation mAP@0.5 + 0.9 * validation mAP@0.5:0.95.",
        "",
        "## Test Metrics",
        "",
        "| Experiment | n | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for experiment, metrics in summary["experiments"].items():
        cells = []
        for metric in METRICS:
            item = metrics[metric]
            cells.append(f"{item['mean']:.4f} +/- {item['std']:.4f} "
                         f"(95% CI {item['ci95_low']:.4f}, {item['ci95_high']:.4f})")
        lines.append(f"| {LABELS.get(experiment, experiment)} | {metrics['precision']['n']} | "
                     + " | ".join(cells) + " |")

    paired = summary["paired_comparison"]
    lines.extend([
        "", "## Paired Candidate Minus Baseline", "",
        f"Seeds: {', '.join(map(str, paired['seeds']))}", "",
        "| Metric | Mean difference | 95% CI | Paired t p | Holm p | Exact sign-flip p |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for metric, item in paired["metrics"].items():
        difference = item["difference_summary"]
        lines.append(f"| {metric} | {difference['mean']:.4f} | "
                     f"[{difference['ci95_low']:.4f}, {difference['ci95_high']:.4f}] | "
                     f"{item['paired_t_pvalue_two_sided']:.4g} | "
                     f"{item['paired_t_pvalue_holm']:.4g} | "
                     f"{item['exact_sign_flip_pvalue_two_sided']:.4g} |")

    lines.extend([
        "", "## Per-Class mAP@0.5:0.95: Candidate Minus Baseline", "",
        "| Class | Baseline mean | Candidate mean | Mean difference | 95% CI | Paired t p | Holm p | Exact sign-flip p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for class_name, item in summary["per_class_paired_comparison"].items():
        difference = item["difference_summary"]
        lines.append(f"| {class_name} | {item['baseline']['mean']:.4f} | "
                     f"{item['candidate']['mean']:.4f} | {difference['mean']:.4f} | "
                     f"[{difference['ci95_low']:.4f}, {difference['ci95_high']:.4f}] | "
                     f"{item['paired_t_pvalue_two_sided']:.4g} | "
                     f"{item['paired_t_pvalue_holm']:.4g} | "
                     f"{item['exact_sign_flip_pvalue_two_sided']:.4g} |")

    lines.extend([
        "", "## Raw Per-Seed Test Metrics", "",
        "| Experiment | Seed | P | R | mAP@0.5 | mAP@0.5:0.95 | Best epoch (1-based) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["raw_per_seed"]:
        lines.append(f"| {LABELS.get(row['experiment'], row['experiment'])} | {row['seed']} | "
                     f"{row['precision']:.6f} | {row['recall']:.6f} | "
                     f"{row['map50']:.6f} | {row['map50_95']:.6f} | {row['best_epoch']} |")
    lines.extend([
        "",
        "The paired t-test assumes approximately normal paired differences. The exact sign-flip "
        "result is also reported because n=5 is small. All p-values remain descriptive; the "
        "current test split is not an untouched holdout.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    project = args.project.resolve()
    summary_path = project / "experiment_summary.csv"
    rows = load_rows(summary_path)
    audit = audit_inputs(project, summary_path, rows, args)
    experiments = {}
    for experiment in sorted({str(row["experiment"]) for row in rows}):
        experiment_rows = [row for row in rows if row["experiment"] == experiment]
        experiments[experiment] = {
            metric: interval([float(row[metric]) for row in experiment_rows])
            for metric in METRICS
        }
    summary = {
        "status": "exploratory_current_test_split",
        "input_audit": audit,
        "experiments": experiments,
        "paired_comparison": paired_analysis(rows, args.baseline, args.candidate),
        "per_class_map50_95": per_class_summary(project, rows),
        "per_class_paired_comparison": per_class_paired_analysis(
            project, rows, args.baseline, args.candidate),
        "raw_per_seed": [
            {key: row[key] for key in ("experiment", "seed", "best_epoch", *METRICS)}
            for row in sorted(rows, key=lambda item: (str(item["experiment"]), int(item["seed"])))
        ],
    }
    output_dir = project / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "statistical_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "STATISTICAL_REPORT.md").write_text(
        markdown_report(summary), encoding="utf-8")
    print(output_dir / "STATISTICAL_REPORT.md")


if __name__ == "__main__":
    main()
