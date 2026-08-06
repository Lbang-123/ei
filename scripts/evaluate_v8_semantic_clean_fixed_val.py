"""Evaluate candidate checkpoints on the frozen v7 validation split only.

This entry point deliberately refuses dataset YAML files or training indexes
that reference test, external, locked, publisher-validation, or validation
images. It never selects or evaluates a test/locked split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
VAL_SCRIPT = ROOT / "val.py"
FIXED_DATASET_ROOT = ROOT / "datasets" / "drowning_10k_multisource_v7"
FIXED_VAL_IMAGES = FIXED_DATASET_ROOT / "images" / "val"
FIXED_VAL_LABELS = FIXED_DATASET_ROOT / "labels" / "val"
EXPECTED_VAL_IMAGE_MANIFEST = (
    "68716C5794EBC9679140CC0B7F8B8C1EDCF66F5616FFC479D291B03233A90660"
)
EXPECTED_VAL_LABEL_MANIFEST = (
    "40BBEE5B1B386DD702EF3FBF78E541E4C9440D9689E3323360BB6251C087C69F"
)
EXPECTED_VAL_IMAGES = 183
EXPECTED_VAL_LABELS = 183

CLASS_NAMES = {
    0: "active_drowning",
    1: "passive_drowning",
    2: "swimming",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PREDICTION_CONFIDENCE = 0.001
NMS_IOU_THRESHOLD = 0.60
OPERATING_CONFIDENCE = 0.25
MATCH_IOU_THRESHOLD = 0.50

BASELINE_MAP50 = 0.524
BASELINE_PASSIVE_TP = 24
BASELINE_PASSIVE_INSTANCES = 53
BASELINE_TOTAL_FP = 97
REQUIRED_PASSIVE_TP = 26
MAXIMUM_TOTAL_FP = 102

ANSI = re.compile(r"\x1b\[[0-9;]*m")
METRIC_LINE = re.compile(
    r"^\s*(all|active_drowning|passive_drowning|swimming)\s+"
    r"(\d+)\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+"
    r"([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$"
)
ALLOWED_DATA_KEYS = {"path", "train", "val", "nc", "names"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one or more checkpoints on the immutable v7 fixed validation "
            "split, calculate fixed-threshold errors, and apply the predeclared "
            "candidate gates. Test, external, and locked paths are refused."
        )
    )
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="One or more candidate YOLOv5 checkpoint paths.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Development YAML containing train and the fixed v7 val only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New or empty directory for val outputs and summaries.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def resolve_from_root(path: Path) -> Path:
    return (path if path.is_absolute() else ROOT / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def files_under(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def manifest_digest(root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = files_under(root)
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper(), len(files)


def path_tokens(value: str) -> list[str]:
    normalized = value.replace("\\", "/").lower()
    tokens: list[str] = []
    for component in normalized.split("/"):
        if component:
            tokens.extend(token for token in re.split(r"[^a-z0-9]+", component) if token)
    return tokens


def forbidden_path_reason(value: str) -> str | None:
    """Return why a general path is forbidden, without opening it."""

    normalized = value.replace("\\", "/").lower()
    components = [component for component in normalized.split("/") if component]
    if "test" in components:
        return "contains a test path component"
    if any(component in {"external", "external_val", "externalval"} for component in components):
        return "contains an external path component"
    if any(
        "locked" in re.split(r"[^a-z0-9]+", component)
        for component in components
    ):
        return "contains a locked path component or filename token"
    if "figshare_v2_val_" in normalized:
        return "contains a Figshare publisher-validation filename"
    if "figshare" in normalized and re.search(
        r"/(?:images|labels)/(?:val|external_val)(?:/|$)", normalized
    ):
        return "contains a Figshare publisher-validation directory"
    return None


def forbidden_training_entry_reason(value: str) -> str | None:
    reason = forbidden_path_reason(value)
    if reason:
        return reason
    normalized = value.replace("\\", "/").lower()
    if re.search(r"/(?:images|labels)/val(?:/|$)", normalized):
        return "training index references validation data"
    return None


def reject_forbidden_path(value: str, context: str) -> None:
    reason = forbidden_path_reason(value)
    if reason:
        raise ValueError(f"Forbidden {context}: {value!r} ({reason})")


def iter_scalar_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, dict):
        for key, nested in value.items():
            strings.append(str(key))
            strings.extend(iter_scalar_strings(nested))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            strings.extend(iter_scalar_strings(nested))
    return strings


def resolve_dataset_entry(entry: str, dataset_root: Path) -> Path:
    path = Path(entry)
    return (path if path.is_absolute() else dataset_root / path).resolve()


def validate_training_source(path: Path) -> None:
    reason = forbidden_training_entry_reason(str(path))
    if reason:
        raise ValueError(f"Forbidden training source: {path} ({reason})")
    if not path.exists():
        raise FileNotFoundError(f"Training source does not exist: {path}")
    if not path.is_file() or path.suffix.lower() != ".txt":
        raise ValueError(
            "Fixed-val-only evaluation requires every YAML train entry to be "
            f"a readable text index so it can be audited: {path}"
        )

    indexed_images = 0
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        entry = raw_line.strip()
        if not entry:
            continue
        indexed_images += 1
        reason = forbidden_training_entry_reason(entry)
        if reason:
            raise ValueError(
                f"Forbidden entry in {path}:{line_number}: {entry!r} ({reason})"
            )
        entry_path = Path(entry)
        resolved = (
            entry_path
            if entry_path.is_absolute()
            else path.parent / entry_path
        ).resolve()
        reason = forbidden_training_entry_reason(str(resolved))
        if reason:
            raise ValueError(
                f"Forbidden resolved entry in {path}:{line_number}: "
                f"{resolved} ({reason})"
            )
    if indexed_images == 0:
        raise ValueError(f"Training index is empty: {path}")


def validate_data_yaml(data_path: Path) -> dict[str, Any]:
    reject_forbidden_path(str(data_path), "data YAML path")
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    parsed = yaml.safe_load(data_path.read_text(encoding="utf-8-sig"))
    if not isinstance(parsed, dict):
        raise TypeError("Dataset YAML must contain a mapping")

    unexpected = set(parsed) - ALLOWED_DATA_KEYS
    if unexpected:
        raise ValueError(
            "Development YAML contains forbidden or unsupported keys: "
            + ", ".join(sorted(str(key) for key in unexpected))
        )
    missing = {"train", "val", "nc", "names"} - set(parsed)
    if missing:
        raise ValueError(
            "Development YAML is missing required keys: "
            + ", ".join(sorted(missing))
        )
    for scalar in iter_scalar_strings(parsed):
        reason = forbidden_path_reason(scalar)
        if reason:
            raise ValueError(
                f"Forbidden value in development YAML: {scalar!r} ({reason})"
            )

    if int(parsed["nc"]) != len(CLASS_NAMES):
        raise ValueError(f"Expected nc=3, got {parsed['nc']!r}")
    names = parsed["names"]
    if isinstance(names, dict):
        normalized_names = [str(names[index]) for index in range(len(CLASS_NAMES))]
    elif isinstance(names, list):
        normalized_names = [str(name) for name in names]
    else:
        raise TypeError("Dataset names must be a list or integer-keyed mapping")
    if normalized_names != list(CLASS_NAMES.values()):
        raise ValueError(
            f"Expected class names {list(CLASS_NAMES.values())}, got {normalized_names}"
        )

    raw_root = parsed.get("path", str(data_path.parent))
    dataset_root = Path(str(raw_root))
    if not dataset_root.is_absolute():
        dataset_root = (ROOT / dataset_root).resolve()
    else:
        dataset_root = dataset_root.resolve()
    reject_forbidden_path(str(dataset_root), "dataset root")

    val_entry = parsed["val"]
    if not isinstance(val_entry, str):
        raise TypeError("Fixed-val YAML must use one string-valued val entry")
    resolved_val = resolve_dataset_entry(val_entry, dataset_root)
    if resolved_val != FIXED_VAL_IMAGES.resolve():
        raise ValueError(
            "YAML val does not resolve to the immutable v7 fixed validation images: "
            f"{resolved_val}"
        )

    train_entries = parsed["train"]
    if isinstance(train_entries, str):
        train_entries = [train_entries]
    if not isinstance(train_entries, list) or not train_entries:
        raise TypeError("Dataset train must be a non-empty string or list")
    resolved_train: list[str] = []
    for entry in train_entries:
        if not isinstance(entry, str):
            raise TypeError(f"Non-string train entry: {entry!r}")
        source = resolve_dataset_entry(entry, dataset_root)
        validate_training_source(source)
        resolved_train.append(str(source))

    return {
        "dataset_root": str(dataset_root),
        "fixed_val": str(resolved_val),
        "train_sources": resolved_train,
        "nc": int(parsed["nc"]),
        "names": normalized_names,
    }


def validate_fixed_val_manifests() -> dict[str, dict[str, str | int]]:
    image_digest, image_count = manifest_digest(FIXED_VAL_IMAGES)
    label_digest, label_count = manifest_digest(FIXED_VAL_LABELS)
    if (image_digest, image_count) != (
        EXPECTED_VAL_IMAGE_MANIFEST,
        EXPECTED_VAL_IMAGES,
    ):
        raise RuntimeError(
            "Fixed val image manifest mismatch: "
            f"got {(image_digest, image_count)}, expected "
            f"{(EXPECTED_VAL_IMAGE_MANIFEST, EXPECTED_VAL_IMAGES)}"
        )
    if (label_digest, label_count) != (
        EXPECTED_VAL_LABEL_MANIFEST,
        EXPECTED_VAL_LABELS,
    ):
        raise RuntimeError(
            "Fixed val label manifest mismatch: "
            f"got {(label_digest, label_count)}, expected "
            f"{(EXPECTED_VAL_LABEL_MANIFEST, EXPECTED_VAL_LABELS)}"
        )
    return {
        "images": {"sha256": image_digest, "files": image_count},
        "labels": {"sha256": label_digest, "files": label_count},
    }


def xywh_to_xyxy(values: list[float]) -> np.ndarray:
    x, y, width, height = values
    return np.asarray(
        [x - width / 2, y - height / 2, x + width / 2, y + height / 2],
        dtype=float,
    )


def parse_label(path: Path, prediction: bool) -> np.ndarray:
    rows: list[list[float]] = []
    if not path.is_file():
        return np.empty((0, 6), dtype=float)
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        expected = 6 if prediction else 5
        if len(fields) != expected:
            raise ValueError(
                f"Unexpected row in {path}:{line_number}: expected "
                f"{expected} fields, got {len(fields)}"
            )
        try:
            class_value = float(fields[0])
            coordinates = [float(value) for value in fields[1:5]]
            confidence = float(fields[5]) if prediction else 1.0
        except ValueError as error:
            raise ValueError(f"Non-numeric row in {path}:{line_number}") from error
        values = [class_value, *coordinates, confidence]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite row in {path}:{line_number}")
        class_id = int(class_value)
        if class_value != class_id or class_id not in CLASS_NAMES:
            raise ValueError(f"Invalid class in {path}:{line_number}: {class_value}")
        rows.append([class_id, *xywh_to_xyxy(coordinates), confidence])
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=float)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(0.0, bottom_right - top_left), axis=1)
    box_area = np.prod(np.maximum(0.0, box[2:] - box[:2]))
    boxes_area = np.prod(np.maximum(0.0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    return intersection / np.maximum(box_area + boxes_area - intersection, 1e-12)


def fixed_threshold_metrics(prediction_dir: Path) -> dict[str, Any]:
    counts = {
        class_id: {"tp": 0, "fp": 0, "fn": 0}
        for class_id in CLASS_NAMES
    }
    images = sorted(
        path
        for path in FIXED_VAL_IMAGES.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for image_path in images:
        ground_truth = parse_label(
            FIXED_VAL_LABELS / f"{image_path.stem}.txt", prediction=False
        )
        predictions = parse_label(
            prediction_dir / f"{image_path.stem}.txt", prediction=True
        )
        if len(predictions):
            predictions = predictions[predictions[:, 5] >= OPERATING_CONFIDENCE]
            predictions = predictions[np.argsort(-predictions[:, 5])]

        for class_id in CLASS_NAMES:
            ground_truth_class = ground_truth[
                ground_truth[:, 0].astype(int) == class_id
            ]
            prediction_class = predictions[
                predictions[:, 0].astype(int) == class_id
            ]
            matched: set[int] = set()
            for detection in prediction_class:
                overlaps = box_iou(detection[1:5], ground_truth_class[:, 1:5])
                candidates = [
                    index
                    for index, overlap in enumerate(overlaps)
                    if overlap >= MATCH_IOU_THRESHOLD and index not in matched
                ]
                if candidates:
                    best = max(candidates, key=lambda index: overlaps[index])
                    matched.add(best)
                    counts[class_id]["tp"] += 1
                else:
                    counts[class_id]["fp"] += 1
            counts[class_id]["fn"] += len(ground_truth_class) - len(matched)

    per_class: dict[str, dict[str, float | int]] = {}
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
    totals: dict[str, float | int] = {
        key: sum(values[key] for values in counts.values())
        for key in ("tp", "fp", "fn")
    }
    totals["precision"] = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    totals["recall"] = totals["tp"] / max(totals["tp"] + totals["fn"], 1)
    return {"images": len(images), "overall": totals, "per_class": per_class}


def parse_log_metrics(log_text: str) -> dict[str, dict[str, float | int]]:
    parsed: dict[str, dict[str, float | int]] = {}
    for raw_line in log_text.splitlines():
        line = ANSI.sub("", raw_line).strip("\r")
        match = METRIC_LINE.match(line)
        if not match:
            continue
        name, images, instances, precision, recall, map50, map50_95 = match.groups()
        parsed[name] = {
            "images": int(images),
            "instances": int(instances),
            "best_f1_precision": float(precision),
            "best_f1_recall": float(recall),
            "map50": float(map50),
            "map50_95": float(map50_95),
        }
    expected = {"all", *CLASS_NAMES.values()}
    if set(parsed) != expected:
        raise RuntimeError(
            "Could not parse all fixed-val metric rows from val.py output; "
            f"found {sorted(parsed)}, expected {sorted(expected)}"
        )
    return parsed


def safe_candidate_name(index: int, weight: Path, weight_hash: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", weight.stem).strip("._-") or "weight"
    return f"candidate_{index:02d}_{stem[:48]}_{weight_hash[:8].lower()}"


def run_fixed_val(
    *,
    weight: Path,
    data_path: Path,
    output: Path,
    candidate_name: str,
    batch_size: int,
    imgsz: int,
    device: str,
    workers: int,
) -> tuple[dict[str, dict[str, float | int]], dict[str, Any], list[str], Path, Path]:
    run_root = output / "val_runs"
    run_dir = run_root / candidate_name
    log_dir = output / "logs"
    log_path = log_dir / f"{candidate_name}.log"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to reuse validation run directory: {run_dir}")
    if log_path.exists():
        raise FileExistsError(f"Refusing to overwrite validation log: {log_path}")
    log_dir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(VAL_SCRIPT),
        "--data",
        str(data_path),
        "--weights",
        str(weight),
        "--batch-size",
        str(batch_size),
        "--imgsz",
        str(imgsz),
        "--conf-thres",
        str(PREDICTION_CONFIDENCE),
        "--iou-thres",
        str(NMS_IOU_THRESHOLD),
        "--task",
        "val",
        "--device",
        device,
        "--workers",
        str(workers),
        "--verbose",
        "--save-txt",
        "--save-conf",
        "--project",
        str(run_root),
        "--name",
        candidate_name,
        "--exist-ok",
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"val.py failed for {weight} with exit code {completed.returncode}; "
            f"see {log_path}"
        )
    yolo_metrics = parse_log_metrics(completed.stdout)
    prediction_dir = run_dir / "labels"
    if not prediction_dir.is_dir():
        raise FileNotFoundError(
            f"val.py did not produce a prediction label directory: {prediction_dir}"
        )
    fixed_metrics = fixed_threshold_metrics(prediction_dir)
    return yolo_metrics, fixed_metrics, command, run_dir, log_path


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.imgsz <= 0 or args.workers < 0:
        raise ValueError("batch-size/imgsz must be positive and workers non-negative")
    if not VAL_SCRIPT.is_file():
        raise FileNotFoundError(VAL_SCRIPT)

    data_path = resolve_from_root(args.data)
    output = resolve_from_root(args.output)
    reject_forbidden_path(str(output), "output path")
    fixed_dataset_root = FIXED_DATASET_ROOT.resolve()
    if output == fixed_dataset_root or fixed_dataset_root in output.parents:
        raise ValueError(
            "Output must not be placed inside the immutable v7 dataset tree: "
            f"{output}"
        )
    data_audit = validate_data_yaml(data_path)
    fixed_val_manifest = validate_fixed_val_manifests()

    weights: list[Path] = []
    seen_weights: set[Path] = set()
    for raw_weight in args.weights:
        weight = resolve_from_root(raw_weight)
        reject_forbidden_path(str(weight), "weight path")
        if not weight.is_file():
            raise FileNotFoundError(weight)
        if weight in seen_weights:
            raise ValueError(f"Duplicate --weights entry: {weight}")
        seen_weights.add(weight)
        weights.append(weight)

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for index, weight in enumerate(weights):
        weight_hash = sha256_file(weight)
        candidate_name = safe_candidate_name(index, weight, weight_hash)
        yolo, fixed, command, run_dir, log_path = run_fixed_val(
            weight=weight,
            data_path=data_path,
            output=output,
            candidate_name=candidate_name,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            device=str(args.device),
            workers=args.workers,
        )
        map50 = float(yolo["all"]["map50"])
        passive = fixed["per_class"]["passive_drowning"]
        total = fixed["overall"]
        gates = {
            "passive_tp_at_least_26": int(passive["tp"]) >= REQUIRED_PASSIVE_TP,
            "overall_map50_at_least_0_524": map50 >= BASELINE_MAP50,
            "total_fp_at_most_102": int(total["fp"]) <= MAXIMUM_TOTAL_FP,
        }
        gates["all_three_pass"] = all(gates.values())
        record = {
            "candidate": candidate_name,
            "weight": str(weight),
            "weight_sha256": weight_hash,
            "run_dir": str(run_dir),
            "log": str(log_path),
            "command": command,
            "yolo": yolo,
            "fixed_conf_0_25_iou_0_50": fixed,
            "deltas_from_baseline": {
                "overall_map50": map50 - BASELINE_MAP50,
                "passive_tp": int(passive["tp"]) - BASELINE_PASSIVE_TP,
                "passive_recall": float(passive["recall"])
                - BASELINE_PASSIVE_TP / BASELINE_PASSIVE_INSTANCES,
                "total_fp": int(total["fp"]) - BASELINE_TOTAL_FP,
            },
            "gates": gates,
        }
        candidates.append(record)
        csv_rows.append(
            {
                "candidate": candidate_name,
                "weight": str(weight),
                "weight_sha256": weight_hash,
                "map50": map50,
                "map50_95": yolo["all"]["map50_95"],
                "overall_tp": total["tp"],
                "overall_fp": total["fp"],
                "overall_fn": total["fn"],
                "active_tp": fixed["per_class"]["active_drowning"]["tp"],
                "active_fp": fixed["per_class"]["active_drowning"]["fp"],
                "active_fn": fixed["per_class"]["active_drowning"]["fn"],
                "passive_tp": passive["tp"],
                "passive_fp": passive["fp"],
                "passive_fn": passive["fn"],
                "passive_recall": passive["recall"],
                "swimming_tp": fixed["per_class"]["swimming"]["tp"],
                "swimming_fp": fixed["per_class"]["swimming"]["fp"],
                "swimming_fn": fixed["per_class"]["swimming"]["fn"],
                "map50_delta": record["deltas_from_baseline"]["overall_map50"],
                "passive_tp_delta": record["deltas_from_baseline"]["passive_tp"],
                "passive_recall_delta": record["deltas_from_baseline"][
                    "passive_recall"
                ],
                "total_fp_delta": record["deltas_from_baseline"]["total_fp"],
                **gates,
            }
        )

    passing = [candidate for candidate in candidates if candidate["gates"]["all_three_pass"]]
    selected = None
    if passing:
        selected = max(
            passing,
            key=lambda candidate: (
                candidate["fixed_conf_0_25_iou_0_50"]["per_class"][
                    "passive_drowning"
                ]["tp"],
                candidate["yolo"]["all"]["map50"],
                -candidate["fixed_conf_0_25_iou_0_50"]["overall"]["fp"],
            ),
        )["candidate"]

    fieldnames = list(csv_rows[0])
    with (output / "machine_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {
        "status": (
            "FIXED_VAL_GATE_PASS_CANDIDATES_AVAILABLE"
            if passing
            else "FIXED_VAL_GATE_FAIL_STOP"
        ),
        "scope": "V7_FIXED_VAL_ONLY",
        "data_yaml": str(data_path),
        "data_audit": data_audit,
        "fixed_val_manifest": fixed_val_manifest,
        "protocol": {
            "prediction_confidence": PREDICTION_CONFIDENCE,
            "nms_iou_threshold": NMS_IOU_THRESHOLD,
            "operating_confidence": OPERATING_CONFIDENCE,
            "matching_iou_threshold": MATCH_IOU_THRESHOLD,
            "batch_size": args.batch_size,
            "imgsz": args.imgsz,
            "device": str(args.device),
            "workers": args.workers,
        },
        "baseline": {
            "map50": BASELINE_MAP50,
            "passive_tp": BASELINE_PASSIVE_TP,
            "passive_instances": BASELINE_PASSIVE_INSTANCES,
            "passive_recall": BASELINE_PASSIVE_TP / BASELINE_PASSIVE_INSTANCES,
            "total_fp": BASELINE_TOTAL_FP,
        },
        "required_gates": {
            "passive_tp_minimum": REQUIRED_PASSIVE_TP,
            "map50_minimum": BASELINE_MAP50,
            "total_fp_maximum": MAXIMUM_TOTAL_FP,
        },
        "candidates": candidates,
        "passing_candidates": [candidate["candidate"] for candidate in passing],
        "selection": selected,
        "test_or_locked_accessed": False,
        "external_accessed": False,
        "stop_before_test_or_locked": not bool(passing),
        "next_step": (
            "A fixed-val passing candidate is available for a separately authorized phase."
            if passing
            else "No candidate passed all gates; stop without accessing test, external, or locked data."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "passing_candidates": summary["passing_candidates"],
                "selection": selected,
                "test_or_locked_accessed": False,
                "summary": str(output / "summary.json"),
                "machine_metrics": str(output / "machine_metrics.csv"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
