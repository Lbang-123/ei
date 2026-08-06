#!/usr/bin/env python3
"""Summarize locked runs and compute paired temporal-block bootstrap CIs."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.metrics import ap_per_class


DATASET = ROOT / "datasets" / "drowning_locked_confirmatory_target_v1"
MANIFEST = ROOT / "reports" / "locked_confirmatory_target_v1" / "annotation_manifest.csv"
EVAL_REPORT = ROOT / "reports" / "locked_confirmatory_evaluation"
RUN_ROOT = ROOT / "runs" / "locked_confirmatory_target_v1"
STATUS = EVAL_REPORT / "status.txt"
OUTPUT_JSON = EVAL_REPORT / "summary.json"
OUTPUT_CSV = EVAL_REPORT / "machine_metrics.csv"
BOOTSTRAP_JSON = EVAL_REPORT / "paired_bootstrap.json"
RUNS = {
    "yolov5n_seed0": ("yolov5n", 0),
    "yolov5n_seed1": ("yolov5n", 1),
    "yolov5n_seed2": ("yolov5n", 2),
    "baseline_seed0": ("baseline", 0),
    "baseline_seed1": ("baseline", 1),
    "baseline_seed2": ("baseline", 2),
    "figshare_seed0": ("figshare", 0),
    "figshare_seed1": ("figshare", 1),
    "figshare_seed2": ("figshare", 2),
    "multisource_seed0": ("multisource", 0),
    "multisource_seed1": ("multisource", 1),
    "multisource_seed2": ("multisource", 2),
    "proposed_seed0": ("proposed", 0),
    "proposed_seed1": ("proposed", 1),
    "proposed_seed2": ("proposed", 2),
}
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
OPERATING_CONFIDENCE = 0.25
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20260726


def xywh_to_xyxy(values: list[float]) -> np.ndarray:
    x, y, width, height = values
    return np.array(
        [x - width / 2, y - height / 2, x + width / 2, y + height / 2],
        dtype=float,
    )


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=float)
    intersection_x1 = np.maximum(box[0], boxes[:, 0])
    intersection_y1 = np.maximum(box[1], boxes[:, 1])
    intersection_x2 = np.minimum(box[2], boxes[:, 2])
    intersection_y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0.0, intersection_x2 - intersection_x1) * np.maximum(
        0.0, intersection_y2 - intersection_y1
    )
    box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    boxes_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    return intersection / np.maximum(box_area + boxes_area - intersection, 1e-12)


def load_ground_truth() -> list[dict[str, object]]:
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = []
    for row in rows:
        label_path = DATASET / row["label"]
        fields = label_path.read_text(encoding="utf-8-sig").split()
        records.append(
            {
                "stem": Path(row["image"]).stem,
                "source": row["source_stem"],
                "timestamp": float(row["timestamp_s"]),
                "block": f'{row["source_stem"]}:{math.floor(float(row["timestamp_s"]))}',
                "class_id": int(fields[0]),
                "box": xywh_to_xyxy([float(value) for value in fields[1:5]]),
            }
        )
    return records


def load_predictions(run_name: str, records: list[dict[str, object]]) -> dict[str, np.ndarray]:
    labels = RUN_ROOT / run_name / "labels"
    if not labels.is_dir():
        raise FileNotFoundError(labels)
    predictions: dict[str, np.ndarray] = {}
    for record in records:
        path = labels / f'{record["stem"]}.txt'
        rows = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                fields = line.split()
                if len(fields) != 6:
                    raise ValueError(f"unexpected prediction format: {path}")
                class_id = int(fields[0])
                box = xywh_to_xyxy([float(value) for value in fields[1:5]])
                confidence = float(fields[5])
                rows.append([*box, confidence, class_id])
        predictions[str(record["stem"])] = (
            np.asarray(rows, dtype=float).reshape(-1, 6)
            if rows
            else np.empty((0, 6), dtype=float)
        )
    return predictions


def evaluate(
    records: list[dict[str, object]], predictions: dict[str, np.ndarray]
) -> dict[str, object]:
    correct_parts = []
    confidence_parts = []
    prediction_class_parts = []
    target_classes = []
    fixed_tp = np.zeros(3, dtype=int)
    fixed_fp = np.zeros(3, dtype=int)
    fixed_gt = np.zeros(3, dtype=int)

    for record in records:
        target_class = int(record["class_id"])
        target_box = np.asarray(record["box"], dtype=float)
        detections = predictions[str(record["stem"])]
        correct = np.zeros((len(detections), len(IOU_THRESHOLDS)), dtype=bool)
        if len(detections):
            same_class = detections[:, 5].astype(int) == target_class
            overlaps = iou(target_box, detections[:, :4])
            for threshold_index, threshold in enumerate(IOU_THRESHOLDS):
                candidates = np.where(same_class & (overlaps >= threshold))[0]
                if len(candidates):
                    best = candidates[np.argmax(overlaps[candidates])]
                    correct[best, threshold_index] = True
            correct_parts.append(correct)
            confidence_parts.append(detections[:, 4])
            prediction_class_parts.append(detections[:, 5])
        target_classes.append(target_class)
        fixed_gt[target_class] += 1
        selected = detections[detections[:, 4] >= OPERATING_CONFIDENCE]
        if len(selected):
            selected_same = selected[:, 5].astype(int) == target_class
            selected_iou = iou(target_box, selected[:, :4])
            matches = np.where(selected_same & (selected_iou >= 0.5))[0]
            matched_index = matches[np.argmax(selected_iou[matches])] if len(matches) else None
            for index, detection in enumerate(selected):
                class_id = int(detection[5])
                if matched_index is not None and index == matched_index:
                    fixed_tp[class_id] += 1
                else:
                    fixed_fp[class_id] += 1

    correct_all = (
        np.concatenate(correct_parts, axis=0)
        if correct_parts
        else np.empty((0, len(IOU_THRESHOLDS)), dtype=bool)
    )
    confidence_all = np.concatenate(confidence_parts) if confidence_parts else np.empty(0)
    prediction_class_all = (
        np.concatenate(prediction_class_parts) if prediction_class_parts else np.empty(0)
    )
    target_all = np.asarray(target_classes, dtype=int)
    tp, fp, precision, recall, f1, ap, classes = ap_per_class(
        correct_all,
        confidence_all,
        prediction_class_all,
        target_all,
        plot=False,
        names=CLASS_NAMES,
    )
    per_class = {}
    for output_index, class_id_value in enumerate(classes):
        class_id = int(class_id_value)
        per_class[CLASS_NAMES[class_id]] = {
            "ap50": float(ap[output_index, 0]),
            "ap50_95": float(ap[output_index].mean()),
            "best_f1_precision": float(precision[output_index]),
            "best_f1_recall": float(recall[output_index]),
            "recall_at_conf_0_25": float(fixed_tp[class_id] / max(fixed_gt[class_id], 1)),
            "precision_at_conf_0_25": float(
                fixed_tp[class_id] / max(fixed_tp[class_id] + fixed_fp[class_id], 1)
            ),
            "targets": int(fixed_gt[class_id]),
        }
    return {
        "overall": {
            "map50": float(np.mean([value["ap50"] for value in per_class.values()])),
            "map50_95": float(
                np.mean([value["ap50_95"] for value in per_class.values()])
            ),
        },
        "per_class": per_class,
    }


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def bootstrap_records(
    records: list[dict[str, object]], rng: np.random.Generator
) -> list[dict[str, object]]:
    by_source_block: dict[str, dict[str, list[dict[str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        by_source_block[str(record["source"])][str(record["block"])].append(record)
    sampled = []
    for source in sorted(by_source_block):
        blocks = sorted(by_source_block[source])
        for block in rng.choice(blocks, size=len(blocks), replace=True):
            sampled.extend(by_source_block[source][str(block)])
    return sampled


def metric_values(result: dict[str, object]) -> dict[str, float]:
    overall = result["overall"]
    active = result["per_class"]["active_drowning"]
    return {
        "map50": float(overall["map50"]),
        "map50_95": float(overall["map50_95"]),
        "active_ap50": float(active["ap50"]),
        "active_recall_at_conf_0_25": float(active["recall_at_conf_0_25"]),
    }


def main() -> int:
    if OUTPUT_JSON.exists() or OUTPUT_CSV.exists() or BOOTSTRAP_JSON.exists():
        raise FileExistsError("statistical outputs already exist; do not overwrite")
    if not STATUS.is_file() or "ALL FIFTEEN LOCKED CONFIRMATORY RUNS COMPLETE" not in STATUS.read_text(
        encoding="utf-8-sig"
    ):
        raise RuntimeError("locked confirmatory runs are incomplete")
    records = load_ground_truth()
    predictions = {name: load_predictions(name, records) for name in RUNS}
    run_results = {name: evaluate(records, predictions[name]) for name in RUNS}

    csv_rows = []
    for run_name, result in run_results.items():
        method, seed = RUNS[run_name]
        csv_rows.append(
            {
                "run": run_name,
                "method": method,
                "seed": seed,
                "class": "all",
                "map50": result["overall"]["map50"],
                "map50_95": result["overall"]["map50_95"],
                "best_f1_precision": "",
                "best_f1_recall": "",
                "precision_at_conf_0_25": "",
                "recall_at_conf_0_25": "",
                "targets": len(records),
            }
        )
        for class_name, values in result["per_class"].items():
            csv_rows.append(
                {
                    "run": run_name,
                    "method": method,
                    "seed": seed,
                    "class": class_name,
                    "map50": values["ap50"],
                    "map50_95": values["ap50_95"],
                    "best_f1_precision": values["best_f1_precision"],
                    "best_f1_recall": values["best_f1_recall"],
                    "precision_at_conf_0_25": values["precision_at_conf_0_25"],
                    "recall_at_conf_0_25": values["recall_at_conf_0_25"],
                    "targets": values["targets"],
                }
            )
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    metrics = ("map50", "map50_95", "active_ap50", "active_recall_at_conf_0_25")
    aggregate: dict[str, object] = {
        "yolov5n": {},
        "baseline": {},
        "figshare": {},
        "multisource": {},
        "proposed": {},
        "delta_by_seed": {},
    }
    for method in ("yolov5n", "baseline", "figshare", "multisource", "proposed"):
        for metric in metrics:
            values = []
            for seed in range(3):
                result = run_results[f"{method}_seed{seed}"]
                values.append(metric_values(result)[metric])
            aggregate[method][metric] = mean_std(values)
    for seed in range(3):
        baseline = metric_values(run_results[f"baseline_seed{seed}"])
        proposed = metric_values(run_results[f"proposed_seed{seed}"])
        aggregate["delta_by_seed"][str(seed)] = {
            metric: proposed[metric] - baseline[metric] for metric in metrics
        }

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_deltas = {metric: [] for metric in metrics}
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = bootstrap_records(records, rng)
        seed_deltas = {metric: [] for metric in metrics}
        for seed in range(3):
            baseline = metric_values(evaluate(sample, predictions[f"baseline_seed{seed}"]))
            proposed = metric_values(evaluate(sample, predictions[f"proposed_seed{seed}"]))
            for metric in metrics:
                seed_deltas[metric].append(proposed[metric] - baseline[metric])
        for metric in metrics:
            bootstrap_deltas[metric].append(float(np.mean(seed_deltas[metric])))
    bootstrap_summary = {
        metric: {
            "mean_delta": float(np.mean(values)),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }
        for metric, values in bootstrap_deltas.items()
    }
    bootstrap_payload = {
        "replicates": BOOTSTRAP_REPLICATES,
        "random_seed": BOOTSTRAP_SEED,
        "method": "paired fixed-source one-second temporal-block bootstrap",
        "scope_limit": (
            "conditional on four observed videos; active/passive between-video uncertainty not estimable"
        ),
        "delta_proposed_minus_baseline": bootstrap_summary,
    }
    BOOTSTRAP_JSON.write_text(
        json.dumps(bootstrap_payload, indent=2) + "\n", encoding="utf-8"
    )

    delta_means = {
        metric: aggregate["proposed"][metric]["mean"]
        - aggregate["baseline"][metric]["mean"]
        for metric in metrics
    }
    positive_seeds = {
        metric: sum(
            aggregate["delta_by_seed"][str(seed)][metric] > 0 for seed in range(3)
        )
        for metric in metrics
    }
    gates = {
        "overall_map50_delta_ge_0_020": delta_means["map50"] >= 0.020,
        "overall_map50_95_delta_ge_0_010": delta_means["map50_95"] >= 0.010,
        "active_ap50_non_regression": delta_means["active_ap50"] >= 0.0,
        "active_recall_0_25_non_regression": (
            delta_means["active_recall_at_conf_0_25"] >= 0.0
        ),
        "map50_positive_in_at_least_2_of_3_seeds": positive_seeds["map50"] >= 2,
    }
    payload = {
        "status": "LOCKED_CONFIRMATORY_RESULTS_OPENED",
        "run_results": run_results,
        "aggregate": aggregate,
        "mean_delta_proposed_minus_baseline": delta_means,
        "positive_seed_counts": positive_seeds,
        "gates": gates,
        "all_performance_gates_pass": all(gates.values()),
        "bootstrap_file": BOOTSTRAP_JSON.relative_to(ROOT).as_posix(),
        "scope_limit": (
            "target-centred set; active is one video; not full-scene deployment validation"
        ),
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
