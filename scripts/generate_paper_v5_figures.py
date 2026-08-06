#!/usr/bin/env python3
"""Generate traceable static and locked-result figures for the v5 manuscript."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper_figures_v5"
METRICS = ROOT / "reports" / "submission_results" / "paper_metrics.json"
FAILURE_SHEET = (
    ROOT
    / "reports"
    / "locked_confirmatory_failure_review"
    / "sheets"
    / "failure_review_01.jpg"
)
COLORS = {
    "blue": "#2F6B9A",
    "cyan": "#46A4B0",
    "orange": "#E48B3A",
    "red": "#C85250",
    "green": "#4A8F62",
    "gray": "#6F7782",
    "light": "#EEF3F6",
}


def setup() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Palatino Linotype", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(OUTPUT / filename, facecolor="white")
    plt.close(fig)


def workflow() -> None:
    fig, ax = plt.subplots(figsize=(6.35, 3.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    nodes = [
        (0.2, 3.0, 3.2, 1.15, "Multi-source data\n10,395 physical images", COLORS["blue"]),
        (4.4, 3.0, 3.2, 1.15, "Integrity and leakage audit\n0 label / exact-image issues", COLORS["cyan"]),
        (8.6, 3.0, 3.2, 1.15, "Staged adaptation\nsource-balanced replay", COLORS["orange"]),
        (8.6, 0.7, 3.2, 1.15, "Blind confirmatory test\n129 targets from 4 videos", COLORS["green"]),
        (0.2, 0.7, 3.2, 1.15, "YOLOv5s reference\nmatched seeds 0, 1, 2", COLORS["gray"]),
        (4.4, 0.7, 3.2, 1.15, "Weight interpolation\nθ = 0.65θb + 0.35θa", COLORS["red"]),
    ]
    for x, y, width, height, label, color in nodes:
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            facecolor=color,
            edgecolor="white",
            linewidth=1.2,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", color="white", fontsize=7.2)

    arrows = [
        ((3.4, 3.58), (4.4, 3.58)),
        ((7.6, 3.58), (8.6, 3.58)),
        ((10.2, 3.0), (10.2, 1.85)),
        ((3.4, 1.28), (4.4, 1.28)),
        ((7.6, 1.28), (8.6, 1.28)),
        ((6.0, 3.0), (2.8, 1.85)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                color="#44515C",
                linewidth=1.4,
            )
        )
    ax.text(
        6.0,
        4.65,
        "Development and model selection",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
    )
    ax.text(10.2, 2.30, "Once-opened blind test\n15 frozen checkpoints", ha="center", va="center", fontsize=7.5, color="#27313A")
    save(fig, "figure1_workflow.png")


def composition() -> None:
    splits = ["Train", "Validation", "Original dev test", "External dev test"]
    active = np.array([3193, 112, 111, 375])
    passive = np.array([1915, 53, 63, 375])
    swimming = np.array([4708, 103, 97, 375])
    images = [8890, 183, 197, 1125]
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(6.35, 3.45))
    ax.bar(x, active, label="Active drowning", color=COLORS["red"])
    ax.bar(x, passive, bottom=active, label="Passive drowning", color=COLORS["orange"])
    ax.bar(x, swimming, bottom=active + passive, label="Swimming", color=COLORS["green"])
    totals = active + passive + swimming
    for index, total in enumerate(totals):
        ax.text(index, total + max(totals) * 0.018, f"{total:,} instances\n{images[index]:,} images", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, splits)
    ax.set_ylabel("Annotated instances")
    ax.set_ylim(0, max(totals) * 1.16)
    ax.grid(axis="y", color="#D9DFE4", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncols=3, loc="upper right", frameon=False)
    save(fig, "figure2_dataset_composition.png")


def development_tradeoff() -> None:
    points = {
        "YOLOv5s reference": (0.447, 0.217, COLORS["gray"]),
        "Figshare adaptation": (0.398, 0.815, COLORS["orange"]),
        "Multi-source adaptation": (0.409, 0.808, COLORS["blue"]),
        "Interpolation α=0.30": (0.453, 0.440, COLORS["cyan"]),
        "Selected α=0.35": (0.452, 0.513, COLORS["red"]),
    }
    fig, ax = plt.subplots(figsize=(6.35, 3.55))
    for label, (x, y, color) in points.items():
        ax.scatter(x, y, s=54, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        positions = {
            "YOLOv5s reference": (x + 0.002, y - 0.052),
            "Figshare adaptation": (x + 0.002, y + 0.018),
            "Multi-source adaptation": (x + 0.002, y - 0.055),
            "Interpolation α=0.30": (0.430, 0.385),
            "Selected α=0.35": (0.430, 0.550),
        }
        arrow = (
            {"arrowstyle": "-", "color": "#7A858E", "linewidth": 0.7}
            if label.startswith("Interpolation") or label.startswith("Selected")
            else None
        )
        ax.annotate(label, (x, y), xytext=positions[label], fontsize=7.5, arrowprops=arrow)
    ax.add_patch(
        FancyArrowPatch(
            points["YOLOv5s reference"][:2],
            points["Multi-source adaptation"][:2],
            arrowstyle="->",
            mutation_scale=10,
            linestyle="--",
            color="#7A858E",
            linewidth=1,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            points["Multi-source adaptation"][:2],
            points["Selected α=0.35"][:2],
            arrowstyle="->",
            mutation_scale=10,
            linestyle="--",
            color="#7A858E",
            linewidth=1,
        )
    )
    ax.axvline(points["YOLOv5s reference"][0], color="#C5CBD0", linewidth=0.8)
    ax.axhline(points["YOLOv5s reference"][1], color="#C5CBD0", linewidth=0.8)
    ax.set_xlabel("Original-domain development mAP@0.5")
    ax.set_ylabel("External-domain development mAP@0.5")
    ax.set_xlim(0.39, 0.46)
    ax.set_ylim(0.15, 0.88)
    ax.grid(color="#E1E6EA", linewidth=0.5)
    ax.set_axisbelow(True)
    save(fig, "figure3_development_tradeoff.png")


def confirmatory(metrics: dict[str, object]) -> None:
    methods = ["yolov5n", "baseline", "figshare", "multisource", "proposed"]
    labels = ["YOLOv5n", "Reference", "Figshare", "Multi-source", "Proposed"]
    colors = [COLORS["cyan"], COLORS["gray"], COLORS["orange"], COLORS["blue"], COLORS["red"]]
    x = np.arange(len(methods))
    width = 0.36
    m50 = [metrics["aggregate"][method]["map50"]["mean"] for method in methods]
    m50_sd = [metrics["aggregate"][method]["map50"]["std"] for method in methods]
    m95 = [metrics["aggregate"][method]["map50_95"]["mean"] for method in methods]
    m95_sd = [metrics["aggregate"][method]["map50_95"]["std"] for method in methods]
    fig, ax = plt.subplots(figsize=(6.35, 3.55))
    ax.bar(x - width / 2, m50, width, yerr=m50_sd, capsize=3, color=colors, alpha=0.95, label="mAP@0.5")
    ax.bar(x + width / 2, m95, width, yerr=m95_sd, capsize=3, color=colors, alpha=0.45, hatch="//", label="mAP@0.5:0.95")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean average precision")
    ax.set_ylim(0, max(m50 + m95) * 1.25 if max(m50 + m95) else 1)
    ax.grid(axis="y", color="#DDE3E7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    save(fig, "figure4_confirmatory_overall.png")


def per_class(metrics: dict[str, object]) -> None:
    classes = ["active_drowning", "passive_drowning", "swimming"]
    labels = ["Active drowning", "Passive drowning", "Swimming"]
    x = np.arange(len(classes))
    width = 0.34
    baseline = [metrics["aggregate"]["baseline"]["per_class"][name]["ap50"]["mean"] for name in classes]
    baseline_sd = [metrics["aggregate"]["baseline"]["per_class"][name]["ap50"]["std"] for name in classes]
    proposed = [metrics["aggregate"]["proposed"]["per_class"][name]["ap50"]["mean"] for name in classes]
    proposed_sd = [metrics["aggregate"]["proposed"]["per_class"][name]["ap50"]["std"] for name in classes]
    fig, ax = plt.subplots(figsize=(6.35, 3.45))
    ax.bar(x - width / 2, baseline, width, yerr=baseline_sd, capsize=3, color=COLORS["gray"], label="YOLOv5s reference")
    ax.bar(x + width / 2, proposed, width, yerr=proposed_sd, capsize=3, color=COLORS["red"], label="Proposed interpolation")
    ax.set_xticks(x, labels)
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, max(baseline + proposed) * 1.25 if max(baseline + proposed) else 1)
    ax.grid(axis="y", color="#DDE3E7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    save(fig, "figure5_confirmatory_per_class.png")


def main() -> int:
    setup()
    workflow()
    composition()
    development_tradeoff()
    generated = [
        "figure1_workflow.png",
        "figure2_dataset_composition.png",
        "figure3_development_tradeoff.png",
    ]
    if METRICS.is_file():
        metrics = json.loads(METRICS.read_text(encoding="utf-8"))
        confirmatory(metrics)
        per_class(metrics)
        generated.extend(
            ["figure4_confirmatory_overall.png", "figure5_confirmatory_per_class.png"]
        )
    if FAILURE_SHEET.is_file():
        shutil.copy2(FAILURE_SHEET, OUTPUT / "figure6_failure_cases.jpg")
        generated.append("figure6_failure_cases.jpg")
    print(json.dumps({"generated": generated}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
