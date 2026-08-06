"""Summarize the fixed v6-v7 comparison, including fixed-threshold errors."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "drowning_v7_fixed_comparison_20260727"
RUN_ROOT = ROOT / "runs" / "drowning_v7_fixed_comparison_20260727"
STATUS = REPORT / "status.txt"
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
DATASETS = {
    "val": ROOT / "datasets" / "drowning_10k_multisource_v7" / "labels" / "val",
    "test": ROOT / "datasets" / "drowning_10k_multisource_v7" / "labels" / "test",
    "external": ROOT / "datasets" / "drowning_10k_multisource_v6" / "labels" / "external_val",
    "locked": ROOT / "datasets" / "drowning_locked_confirmatory_target_v1" / "labels" / "test",
}
WEIGHTS = {
    "v6": ROOT / "runs" / "drowning_v6_final" / "weights" / "balanced_alpha_0.35.pt",
    "v7": ROOT / "runs" / "drowning_v7_final" / "weights" / "balanced_alpha_0.35_seed0.pt",
}
OPERATING_CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50
ANSI = re.compile(r"\x1b\[[0-9;]*m")
METRIC_LINE = re.compile(
    r"^\s*(all|active_drowning|passive_drowning|swimming)\s+"
    r"(\d+)\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+"
    r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def xywh_to_xyxy(values: list[float]) -> np.ndarray:
    x, y, width, height = values
    return np.asarray(
        [x - width / 2, y - height / 2, x + width / 2, y + height / 2],
        dtype=float,
    )


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=float)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(0.0, bottom_right - top_left), axis=1)
    box_area = np.prod(np.maximum(0.0, box[2:] - box[:2]))
    boxes_area = np.prod(np.maximum(0.0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    return intersection / np.maximum(box_area + boxes_area - intersection, 1e-12)


def parse_label(path: Path, prediction: bool) -> np.ndarray:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            expected = 6 if prediction else 5
            if len(fields) != expected:
                raise ValueError(f"Unexpected row in {path}: {line}")
            class_id = int(fields[0])
            box = xywh_to_xyxy([float(value) for value in fields[1:5]])
            confidence = float(fields[5]) if prediction else 1.0
            rows.append([class_id, *box, confidence])
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def fixed_threshold_metrics(
    label_dir: Path,
    prediction_dir: Path,
    class_thresholds: dict[int, float] | None = None,
) -> dict[str, object]:
    counts = {
        class_id: {"tp": 0, "fp": 0, "fn": 0}
        for class_id in CLASS_NAMES
    }
    for ground_truth_path in sorted(label_dir.glob("*.txt")):
        ground_truth = parse_label(ground_truth_path, prediction=False)
        predictions = parse_label(
            prediction_dir / ground_truth_path.name,
            prediction=True,
        )
        thresholds = class_thresholds or {
            class_id: OPERATING_CONFIDENCE for class_id in CLASS_NAMES
        }
        predictions = predictions[
            np.asarray(
                [
                    confidence >= thresholds[int(class_id)]
                    for class_id, confidence in predictions[:, [0, 5]]
                ],
                dtype=bool,
            )
        ]
        if len(predictions):
            predictions = predictions[np.argsort(-predictions[:, 5])]

        for class_id in CLASS_NAMES:
            gt = ground_truth[ground_truth[:, 0].astype(int) == class_id]
            pred = predictions[predictions[:, 0].astype(int) == class_id]
            matched: set[int] = set()
            for detection in pred:
                overlaps = iou(detection[1:5], gt[:, 1:5])
                candidates = [
                    index
                    for index, overlap in enumerate(overlaps)
                    if overlap >= IOU_THRESHOLD and index not in matched
                ]
                if candidates:
                    best = max(candidates, key=lambda index: overlaps[index])
                    matched.add(best)
                    counts[class_id]["tp"] += 1
                else:
                    counts[class_id]["fp"] += 1
            counts[class_id]["fn"] += len(gt) - len(matched)

    per_class = {}
    for class_id, name in CLASS_NAMES.items():
        tp = counts[class_id]["tp"]
        fp = counts[class_id]["fp"]
        fn = counts[class_id]["fn"]
        per_class[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
        }
    totals = {
        key: sum(values[key] for values in counts.values())
        for key in ("tp", "fp", "fn")
    }
    totals["precision"] = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    totals["recall"] = totals["tp"] / max(totals["tp"] + totals["fn"], 1)
    return {"overall": totals, "per_class": per_class}


def log_metrics(path: Path) -> dict[str, dict[str, float | int]]:
    parsed = {}
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    for raw_line in raw.decode(encoding, errors="replace").splitlines():
        line = ANSI.sub("", raw_line)
        match = METRIC_LINE.match(line)
        if match:
            name, images, instances, precision, recall, map50, map50_95 = match.groups()
            parsed[name] = {
                "images": int(images),
                "instances": int(instances),
                "best_f1_precision": float(precision),
                "best_f1_recall": float(recall),
                "map50": float(map50),
                "map50_95": float(map50_95),
            }
    if set(parsed) != {"all", *CLASS_NAMES.values()}:
        raise RuntimeError(f"Could not parse all classes from {path}")
    return parsed


def main() -> None:
    if not STATUS.is_file() or "ALL EIGHT FIXED COMPARISONS COMPLETE" not in STATUS.read_text(
        encoding="utf-8-sig"
    ):
        raise RuntimeError("Fixed comparison is incomplete")
    output_json = REPORT / "summary.json"
    output_csv = REPORT / "machine_metrics.csv"
    if output_json.exists() or output_csv.exists():
        raise FileExistsError("Summary outputs already exist; refusing to overwrite")

    results: dict[str, dict[str, object]] = defaultdict(dict)
    rows = []
    for model in ("v6", "v7"):
        for dataset, label_dir in DATASETS.items():
            log = log_metrics(REPORT / f"{model}_{dataset}.log")
            fixed = fixed_threshold_metrics(
                label_dir,
                RUN_ROOT / f"{model}_{dataset}" / "labels",
            )
            results[model][dataset] = {"yolo": log, "fixed_conf_0_25": fixed}
            for class_name in ("all", *CLASS_NAMES.values()):
                yolo = log[class_name]
                fixed_values = (
                    fixed["overall"] if class_name == "all" else fixed["per_class"][class_name]
                )
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "class": class_name,
                        **yolo,
                        "fixed_tp": fixed_values["tp"],
                        "fixed_fp": fixed_values["fp"],
                        "fixed_fn": fixed_values["fn"],
                        "fixed_precision_at_0_25": fixed_values["precision"],
                        "fixed_recall_at_0_25": fixed_values["recall"],
                    }
                )

    deltas = {}
    gates = {}
    for dataset in DATASETS:
        v6 = results["v6"][dataset]
        v7 = results["v7"][dataset]
        passive_v6 = v6["fixed_conf_0_25"]["per_class"]["passive_drowning"]
        passive_v7 = v7["fixed_conf_0_25"]["per_class"]["passive_drowning"]
        total_v6 = v6["fixed_conf_0_25"]["overall"]
        total_v7 = v7["fixed_conf_0_25"]["overall"]
        map_delta = v7["yolo"]["all"]["map50"] - v6["yolo"]["all"]["map50"]
        recall_delta = passive_v7["recall"] - passive_v6["recall"]
        fp_delta = total_v7["fp"] - total_v6["fp"]
        fp_allowance = max(5, round(total_v6["fp"] * 0.05))
        deltas[dataset] = {
            "overall_map50": map_delta,
            "passive_recall_at_conf_0_25": recall_delta,
            "total_false_positives_at_conf_0_25": fp_delta,
        }
        gates[dataset] = {
            "passive_recall_gain_at_least_0_03": recall_delta >= 0.03,
            "overall_map50_non_decrease": map_delta >= 0.0,
            "false_positives_not_materially_increased": fp_delta <= fp_allowance,
            "false_positive_allowance": fp_allowance,
        }
        gates[dataset]["all_three_pass"] = all(
            gates[dataset][key]
            for key in (
                "passive_recall_gain_at_least_0_03",
                "overall_map50_non_decrease",
                "false_positives_not_materially_increased",
            )
        )

    summary = {
        "status": "FIXED_COMPARISON_COMPLETE",
        "operating_confidence": OPERATING_CONFIDENCE,
        "iou_threshold": IOU_THRESHOLD,
        "checkpoint_sha256": {name: sha256(path) for name, path in WEIGHTS.items()},
        "results": results,
        "deltas_v7_minus_v6": deltas,
        "gates": gates,
        "primary_gate_pass_test_and_locked": gates["test"]["all_three_pass"]
        and gates["locked"]["all_three_pass"],
        "selection_note": (
            "v7 used the predeclared alpha=0.35 interpolation. Test, external, "
            "and locked outputs were not used to select this checkpoint."
        ),
    }
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"deltas": deltas, "gates": gates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
