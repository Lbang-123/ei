#!/usr/bin/env python3
"""Run reproducible, leakage-aware baseline experiments."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = ROOT / "runs" / "train_clean"
MODEL_CONFIGS = {
    # YOLOv5n and BATNet deliberately share the same COCO initialization.
    "yolov5n": ("models/yolov5n.yaml", "weights/yolov5n.pt"),
    "batnet": ("models/BATNet.yaml", "weights/yolov5n.pt"),
    "yolov5s": ("models/yolov5s.yaml", "weights/yolov5s.pt"),
}
YOLOV5N_URL = (
    "https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5n.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(MODEL_CONFIGS),
        default=["yolov5n", "batnet", "yolov5s"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--data", default="data/drowning_clean.yaml")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--patience",
        type=int,
        default=100,
        help="Use >= epochs to keep every model on the same training budget",
    )
    parser.add_argument("--smoke", action="store_true", help="Run one epoch in runs/smoke_clean")
    return parser.parse_args()


def ensure_weights() -> None:
    target = ROOT / "weights" / "yolov5n.pt"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pt.tmp")
    print(f"Downloading official YOLOv5n weights: {YOLOV5N_URL}", flush=True)
    try:
        urllib.request.urlretrieve(YOLOV5N_URL, temporary)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def best_metrics(result_csv: Path) -> dict[str, float | int]:
    with result_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [
            {str(key).strip(): str(value).strip() for key, value in row.items()}
            for row in reader
        ]
    best = max(rows, key=lambda row: float(row["metrics/mAP_0.5:0.95"]))
    return {
        "best_epoch": int(best["epoch"]) + 1,
        "precision": float(best["metrics/precision"]),
        "recall": float(best["metrics/recall"]),
        "map50": float(best["metrics/mAP_0.5"]),
        "map50_95": float(best["metrics/mAP_0.5:0.95"]),
    }


def main() -> None:
    args = parse_args()
    ensure_weights()
    epochs = 1 if args.smoke else args.epochs
    project = ROOT / "runs" / "smoke_clean" if args.smoke else args.project.resolve()
    data = (ROOT / args.data).resolve()
    if not data.is_file():
        raise SystemExit(f"Missing data config: {data}")
    if args.patience < epochs:
        raise SystemExit("--patience must be >= --epochs for a fair fixed training budget")

    summary: list[dict[str, object]] = []
    for seed in args.seeds:
        for model_name in args.models:
            cfg_name, weight_name = MODEL_CONFIGS[model_name]
            run_name = f"{model_name}_ota_eiou_seed{seed}"
            save_dir = project / run_name
            if save_dir.exists():
                result_csv = save_dir / "results.csv"
                if args.smoke and result_csv.is_file():
                    print(f"Reusing completed smoke run: {save_dir}", flush=True)
                    summary.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "epochs": epochs,
                            "imgsz": args.imgsz,
                            "batch_size": args.batch_size,
                            "initial_weights": weight_name,
                            **best_metrics(result_csv),
                        }
                    )
                    continue
                raise SystemExit(f"Refusing to overwrite existing run: {save_dir}")
            command = [
                sys.executable,
                str(ROOT / "train.py"),
                "--weights",
                str(ROOT / weight_name),
                "--cfg",
                str(ROOT / cfg_name),
                "--data",
                str(data),
                "--epochs",
                str(epochs),
                "--imgsz",
                str(args.imgsz),
                "--batch-size",
                str(args.batch_size),
                "--workers",
                str(args.workers),
                "--device",
                args.device,
                "--patience",
                str(args.patience),
                "--seed",
                str(seed),
                "--project",
                str(project),
                "--name",
                run_name,
                "--save-period",
                "10",
            ]
            print("\n" + "=" * 72, flush=True)
            print(f"Running {run_name}: {' '.join(command)}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            metrics = best_metrics(save_dir / "results.csv")
            summary.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "epochs": epochs,
                    "imgsz": args.imgsz,
                    "batch_size": args.batch_size,
                    "initial_weights": weight_name,
                    **metrics,
                }
            )
            (project / "experiment_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
