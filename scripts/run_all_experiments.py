#!/usr/bin/env python3
"""Run reproducible BATNet comparison and ablation experiments.

Each checkpoint is selected on the validation split with the standard YOLOv5
fitness (0.1 * mAP@0.5 + 0.9 * mAP@0.5:0.95) and evaluated once on the current
test split. The current split is exploratory because it has already been
inspected during model development. Existing runs are reused unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Experiment:
    name: str
    label: str
    groups: tuple[str, ...]
    cfg: str
    weights: str
    loss: str


EXPERIMENTS = {
    "yolov5n": Experiment(
        name="yolov5n_default",
        label="YOLOv5n",
        groups=("comparison", "ablation"),
        cfg="models/yolov5n.yaml",
        weights="weights/yolov5n.pt",
        loss="yolov5",
    ),
    "yolov5n_ota": Experiment(
        name="yolov5n_ota",
        label="YOLOv5n + dynamic-k/Focal-EIoU",
        groups=("ablation",),
        cfg="models/yolov5n.yaml",
        weights="weights/yolov5n.pt",
        loss="ota",
    ),
    "batnet_cam": Experiment(
        name="batnet_cam_default",
        label="BATNet (YOLOv5n + CAM)",
        groups=("comparison", "ablation"),
        cfg="models/BATNet.yaml",
        weights="weights/yolov5n.pt",
        loss="yolov5",
    ),
    "batnet": Experiment(
        name="batnet_ota",
        label="CAM + dynamic-k/Focal-EIoU",
        groups=("ablation",),
        cfg="models/BATNet.yaml",
        weights="weights/yolov5n.pt",
        loss="ota",
    ),
    "batnet_bifpn": Experiment(
        name="batnet_bifpn_cam_ota",
        label="BiFPN + CAM + dynamic-k/Focal-EIoU",
        groups=("ablation",),
        cfg="models/BATNet_BiFPN_CAM.yaml",
        weights="weights/yolov5n.pt",
        loss="ota",
    ),
    "yolov5s": Experiment(
        name="yolov5s_default",
        label="YOLOv5s",
        groups=("comparison",),
        cfg="models/yolov5s.yaml",
        weights="weights/yolov5s.pt",
        loss="yolov5",
    ),
}

METRIC_KEYS = ("precision", "recall", "map50", "map50_95")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=("comparison", "ablation"),
                        default=["comparison", "ablation"])
    parser.add_argument("--experiments", nargs="+", choices=tuple(EXPERIMENTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--data", default="data/drowning_clean.yaml")
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "paper_experiments_v2")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--hyp", default="")
    parser.add_argument("--image-weights", action="store_true",
                        help="Use class-performance-aware image sampling")
    parser.add_argument("--multi-scale", action="store_true",
                        help="Randomly vary training resolution by +/-50 percent")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=("SGD", "Adam", "AdamW"), default="SGD")
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch for integration testing")
    return parser.parse_args()


def selected_experiments(args: argparse.Namespace) -> list[Experiment]:
    if args.experiments:
        return [EXPERIMENTS[name] for name in args.experiments]
    groups = set(args.groups)
    return [experiment for experiment in EXPERIMENTS.values()
            if groups.intersection(experiment.groups)]


def validation_selection(result_csv: Path) -> dict[str, float | int]:
    with result_csv.open(encoding="utf-8", newline="") as handle:
        rows = [{str(key).strip(): str(value).strip() for key, value in row.items()}
                for row in csv.DictReader(handle)]
    if not rows:
        raise RuntimeError(f"No epochs found in {result_csv}")
    def checkpoint_fitness(row: dict[str, str]) -> float:
        return (0.1 * float(row["metrics/mAP_0.5"])
                + 0.9 * float(row["metrics/mAP_0.5:0.95"]))

    best = max(rows, key=checkpoint_fitness)
    return {
        "checkpoint_selection": "0.1*val_map50+0.9*val_map50_95",
        "best_epoch": int(best["epoch"]) + 1,
        "val_fitness": checkpoint_fitness(best),
        "val_precision": float(best["metrics/precision"]),
        "val_recall": float(best["metrics/recall"]),
        "val_map50": float(best["metrics/mAP_0.5"]),
        "val_map50_95": float(best["metrics/mAP_0.5:0.95"]),
    }


def run_training(experiment: Experiment, run_name: str, save_dir: Path,
                 args: argparse.Namespace, data: Path, epochs: int) -> None:
    result_csv = save_dir / "results.csv"
    last_pt = save_dir / "weights" / "last.pt"
    if result_csv.is_file():
        with result_csv.open(encoding="utf-8", newline="") as handle:
            completed_epochs = sum(1 for _ in csv.DictReader(handle))
        if completed_epochs >= epochs:
            print(f"[REUSE] {run_name}: {completed_epochs} epochs complete", flush=True)
            return
        if last_pt.is_file():
            print(f"[RESUME] {run_name}: {completed_epochs}/{epochs} epochs", flush=True)
            subprocess.run(
                [sys.executable, str(ROOT / "train.py"), "--resume", str(last_pt)],
                cwd=ROOT,
                check=True,
            )
            return
        raise RuntimeError(f"Incomplete run has no checkpoint: {save_dir}")
    if save_dir.exists():
        raise RuntimeError(f"Refusing to overwrite non-empty or invalid run: {save_dir}")

    command = [
        sys.executable,
        str(ROOT / "train.py"),
        "--weights", str(ROOT / experiment.weights),
        "--cfg", str(ROOT / experiment.cfg),
        "--data", str(data),
        "--loss", experiment.loss,
        "--epochs", str(epochs),
        "--imgsz", str(args.imgsz),
        "--batch-size", str(args.batch_size),
        "--workers", str(args.workers),
        "--device", args.device,
        "--patience", str(epochs),
        "--seed", run_name.rsplit("seed", 1)[-1],
        "--project", str(args.project),
        "--name", run_name,
        "--save-period", "10",
    ]
    if args.hyp:
        command.extend(("--hyp", args.hyp))
    if args.image_weights:
        command.append("--image-weights")
    if args.multi_scale:
        command.append("--multi-scale")
    if args.label_smoothing:
        command.extend(("--label-smoothing", str(args.label_smoothing)))
    if args.optimizer != "SGD":
        command.extend(("--optimizer", args.optimizer))
    if args.cos_lr:
        command.append("--cos-lr")
    print(f"[TRAIN] {experiment.label}, loss={experiment.loss}, run={run_name}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def evaluate_test(experiment: Experiment, run_name: str, save_dir: Path,
                  args: argparse.Namespace, data: Path) -> dict[str, object]:
    metrics_path = save_dir / "test_metrics.json"
    if metrics_path.is_file():
        print(f"[REUSE] test metrics for {run_name}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise RuntimeError(f"Missing best checkpoint: {best_pt}")

    from val import run as validate

    results, maps, times = validate(
        data=str(data),
        weights=str(best_pt),
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        task="test",
        device=args.device,
        workers=args.workers,
        verbose=True,
        project=args.project / "test",
        name=run_name,
        exist_ok=True,
        plots=False,
    )
    data_config = yaml.safe_load(data.read_text(encoding="utf-8"))
    names = data_config["names"]
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    metrics = {
        "precision": float(results[0]),
        "recall": float(results[1]),
        "map50": float(results[2]),
        "map50_95": float(results[3]),
        "per_class_map50_95": {str(name): float(value) for name, value in zip(names, maps)},
        "inference_ms_per_image": float(times[1]),
        "nms_ms_per_image": float(times[2]),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["experiment"]), []).append(row)

    output = []
    for name, group_rows in grouped.items():
        first = group_rows[0]
        item: dict[str, object] = {
            "experiment": name,
            "label": first["label"],
            "groups": first["groups"],
            "cfg": first["cfg"],
            "loss": first["loss"],
            "runs": len(group_rows),
        }
        for key in METRIC_KEYS:
            values = [float(row[key]) for row in group_rows]
            item[f"{key}_mean"] = statistics.fmean(values)
            item[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        output.append(item)
    return output


def write_summaries(project: Path, rows: list[dict[str, object]]) -> None:
    project.mkdir(parents=True, exist_ok=True)
    (project / "experiment_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    aggregate_rows = aggregate(rows)
    (project / "aggregate_summary.json").write_text(
        json.dumps(aggregate_rows, indent=2), encoding="utf-8"
    )
    if rows:
        with (project / "experiment_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[key for key in rows[0]
                                                        if key != "per_class_map50_95"])
            writer.writeheader()
            writer.writerows({key: value for key, value in row.items()
                              if key != "per_class_map50_95"} for row in rows)


def main() -> None:
    args = parse_args()
    epochs = 1 if args.smoke else args.epochs
    if args.smoke and args.project == ROOT / "runs" / "paper_experiments_v2":
        args.project = ROOT / "runs" / "smoke_paper_v2"
    else:
        args.project = args.project.resolve()
    data = (ROOT / args.data).resolve()
    if not data.is_file():
        raise SystemExit(f"Missing data config: {data}")

    experiments = selected_experiments(args)
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        for experiment in experiments:
            run_name = f"{experiment.name}_seed{seed}"
            save_dir = args.project / run_name
            run_training(experiment, run_name, save_dir, args, data, epochs)
            selection = validation_selection(save_dir / "results.csv")
            test_metrics = evaluate_test(experiment, run_name, save_dir, args, data)
            row = {
                "experiment": experiment.name,
                "label": experiment.label,
                "groups": "+".join(experiment.groups),
                "seed": seed,
                "epochs": epochs,
                "imgsz": args.imgsz,
                "batch_size": args.batch_size,
                "image_weights": args.image_weights,
                "multi_scale": args.multi_scale,
                "label_smoothing": args.label_smoothing,
                "optimizer": args.optimizer,
                "cos_lr": args.cos_lr,
                "cfg": experiment.cfg,
                "weights": experiment.weights,
                "loss": experiment.loss,
                **selection,
                **test_metrics,
            }
            rows.append(row)
            write_summaries(args.project, rows)

    print(json.dumps(aggregate(rows), indent=2))


if __name__ == "__main__":
    main()
