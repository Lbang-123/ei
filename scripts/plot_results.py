#!/usr/bin/env python3
"""Generate paper figures from the audited five-seed experiment summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "runs" / "paper_experiments_v2"
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 160,
    "savefig.dpi": 300,
})


def load_summary() -> dict[str, list[dict[str, object]]]:
    with (PROJECT / "experiment_summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        row["seed"] = int(row["seed"])
        for key in ("precision", "recall", "map50", "map50_95"):
            row[key] = float(row[key])
        grouped.setdefault(str(row["experiment"]), []).append(row)
    for experiment, experiment_rows in grouped.items():
        seeds = sorted(int(row["seed"]) for row in experiment_rows)
        if seeds != SEEDS:
            raise RuntimeError(f"{experiment}: expected seeds {SEEDS}, found {seeds}")
        experiment_rows.sort(key=lambda row: int(row["seed"]))
    return grouped


def mean_sd(rows: list[dict[str, object]], metric: str) -> tuple[float, float]:
    values = np.asarray([float(row[metric]) for row in rows], dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def load_curve(path: Path) -> tuple[list[int], list[float], list[float]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [{str(key).strip(): str(value).strip() for key, value in row.items()}
                for row in csv.DictReader(handle)]
    return (
        [int(row["epoch"]) + 1 for row in rows],
        [float(row["metrics/mAP_0.5"]) for row in rows],
        [float(row["metrics/mAP_0.5:0.95"]) for row in rows],
    )


def add_bars(ax: plt.Axes, labels: list[str], means: list[float], sds: list[float],
             colors: list[str], title: str, upper: float) -> None:
    x = np.arange(len(labels))
    bars = ax.bar(x, means, width=0.62, yerr=sds, capsize=4, color=colors,
                  edgecolor="white", linewidth=0.8, error_kw={"linewidth": 1.2})
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, upper)
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar, mean, sd in zip(bars, means, sds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + sd + upper * 0.018,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=8)


def main() -> None:
    grouped = load_summary()
    plot_data: dict[str, object] = {}

    comparison = [
        ("yolov5n_default", "YOLOv5n", "#4C78A8"),
        ("batnet_cam_default", "BATNet-CAM", "#E45756"),
        ("yolov5s_default", "YOLOv5s", "#54A24B"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    comparison_data = {}
    for ax, metric, title, upper in (
        (axes[0], "map50", "mAP@0.5", 0.45),
        (axes[1], "map50_95", "mAP@0.5:0.95", 0.24),
    ):
        values = [mean_sd(grouped[key], metric) for key, _, _ in comparison]
        add_bars(ax, [label for _, label, _ in comparison],
                 [value[0] for value in values], [value[1] for value in values],
                 [color for _, _, color in comparison], title, upper)
        comparison_data[metric] = {
            key: {"mean": value[0], "sample_sd": value[1]}
            for (key, _, _), value in zip(comparison, values)
        }
    fig.suptitle("Five-seed exploratory comparison (mean +/- sample SD)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "comparison_bar.png", bbox_inches="tight")
    plt.close(fig)
    plot_data["comparison"] = comparison_data

    ablation = [
        ("yolov5n_default", "Baseline", "#7F7F7F"),
        ("yolov5n_ota", "Dyn-k\n+ FEIoU", "#F2CF5B"),
        ("batnet_cam_default", "CAM", "#E45756"),
        ("batnet_ota", "CAM + Dyn-k\n+ FEIoU", "#B279A2"),
        ("batnet_bifpn_cam_ota", "BiFPN + CAM\n+ Dyn-k + FEIoU", "#59A14F"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ablation_data = {}
    for ax, metric, title, upper in (
        (axes[0], "map50", "mAP@0.5", 0.42),
        (axes[1], "map50_95", "mAP@0.5:0.95", 0.19),
    ):
        values = [mean_sd(grouped[key], metric) for key, _, _ in ablation]
        add_bars(ax, [label for _, label, _ in ablation],
                 [value[0] for value in values], [value[1] for value in values],
                 [color for _, _, color in ablation], title, upper)
        ax.tick_params(axis="x", labelsize=8)
        ablation_data[metric] = {
            key: {"mean": value[0], "sample_sd": value[1]}
            for (key, _, _), value in zip(ablation, values)
        }
    fig.suptitle("Five-seed exploratory ablation (mean +/- sample SD)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "ablation_bar.png", bbox_inches="tight")
    plt.close(fig)
    plot_data["ablation"] = ablation_data

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    curves = [
        ("yolov5n_default_seed0", "YOLOv5n", "#4C78A8"),
        ("batnet_cam_default_seed0", "BATNet-CAM", "#E45756"),
        ("yolov5s_default_seed0", "YOLOv5s", "#54A24B"),
    ]
    for run_name, label, color in curves:
        epochs, map50, map50_95 = load_curve(PROJECT / run_name / "results.csv")
        axes[0].plot(epochs, map50, color=color, label=label, linewidth=1.2)
        axes[1].plot(epochs, map50_95, color=color, label=label, linewidth=1.2)
    for ax, title in ((axes[0], "Validation mAP@0.5"),
                      (axes[1], "Validation mAP@0.5:0.95")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title.replace("Validation ", ""))
        ax.set_title(title)
        ax.set_xlim(1, 100)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    fig.suptitle("Seed 0 validation trajectories (illustrative only)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", bbox_inches="tight")
    plt.close(fig)

    analysis = json.loads(
        (PROJECT / "analysis" / "statistical_summary.json").read_text(encoding="utf-8"))
    classes = ["active_drowning", "passive_drowning", "swimming"]
    baseline = [analysis["per_class_paired_comparison"][name]["baseline"]["mean"]
                for name in classes]
    candidate = [analysis["per_class_paired_comparison"][name]["candidate"]["mean"]
                 for name in classes]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    width = 0.36
    ax.bar(x - width / 2, baseline, width, label="YOLOv5n", color="#4C78A8")
    ax.bar(x + width / 2, candidate, width, label="BATNet-CAM", color="#E45756")
    ax.set_xticks(x, [name.replace("_", "\n") for name in classes])
    ax.set_ylim(0, 0.32)
    ax.set_ylabel("Mean mAP@0.5:0.95")
    ax.set_title("Five-seed exploratory per-class comparison")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "per_class_comparison.png", bbox_inches="tight")
    plt.close(fig)
    plot_data["per_class"] = dict(zip(classes, zip(baseline, candidate)))

    (OUT / "plot_data.json").write_text(json.dumps(plot_data, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
