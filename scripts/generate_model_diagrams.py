#!/usr/bin/env python3
"""Draw code-faithful BATNet-CAM architecture diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str,
        face: str, edge: str, fontsize: float = 9.0) -> None:
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                           linewidth=1.4, edgecolor=edge, facecolor=face)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float],
          color: str = "#333333", style: str = "-") -> None:
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                            linewidth=1.2, color=color, linestyle=style,
                            shrinkA=2, shrinkB=2)
    ax.add_patch(patch)


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.45, 6)
    ax.axis("off")

    box(ax, 0.25, 2.45, 1.25, 1.0, "Input\n640 x 640", "#F4F4F4", "#555555", 10)
    ax.text(3.0, 5.62, "YOLOv5n backbone", ha="center", fontsize=11, fontweight="bold")
    box(ax, 2.05, 4.25, 1.9, 0.72, "P3: layer 4\n80 x 80", "#DCE6F1", "#4C78A8")
    box(ax, 2.05, 2.65, 1.9, 0.72, "P4: layer 6\n40 x 40", "#DCE6F1", "#4C78A8")
    box(ax, 2.05, 1.05, 1.9, 0.72, "P5: SPPF + Conv\n20 x 20", "#DCE6F1", "#4C78A8")

    arrow(ax, (1.5, 2.95), (2.03, 2.95))
    arrow(ax, (3.0, 4.24), (3.0, 3.39))
    arrow(ax, (3.0, 2.64), (3.0, 1.79))

    ax.text(6.05, 5.62, "Standard PANet neck", ha="center", fontsize=11, fontweight="bold")
    box(ax, 5.1, 4.25, 1.9, 0.72, "P3 fusion + C3\n(layer 17)", "#E2F0D9", "#59A14F")
    box(ax, 5.1, 2.65, 1.9, 0.72, "P4 fusion + C3\n(layer 20)", "#E2F0D9", "#59A14F")
    box(ax, 5.1, 1.05, 1.9, 0.72, "P5 fusion + C3\n(layer 24)", "#E2F0D9", "#59A14F")
    box(ax, 4.18, 0.03, 1.55, 0.62, "CAM on P5 path\n(layer 22)", "#FDE0DD", "#E45756", 8.5)

    arrow(ax, (3.97, 4.61), (5.08, 4.61))
    arrow(ax, (3.97, 3.01), (5.08, 3.01))
    arrow(ax, (3.97, 1.41), (4.93, 0.66), color="#E45756")
    arrow(ax, (5.74, 0.34), (6.08, 1.03), color="#E45756")
    arrow(ax, (6.05, 4.24), (6.05, 3.39))
    arrow(ax, (6.05, 2.64), (6.05, 1.79))
    arrow(ax, (6.28, 1.79), (6.28, 2.64), color="#777777", style="--")
    arrow(ax, (6.28, 3.39), (6.28, 4.24), color="#777777", style="--")

    box(ax, 8.0, 1.72, 2.55, 2.58,
        "Detect at P3, P4, P5\n\nEvery scale predicts:\n- active_drowning\n- passive_drowning\n- swimming",
        "#FFF2CC", "#B8860B", 9.5)
    arrow(ax, (7.02, 4.61), (7.98, 3.78))
    arrow(ax, (7.02, 3.01), (7.98, 3.01))
    arrow(ax, (7.02, 1.41), (7.98, 2.24))

    ax.text(5.5, 5.94, "BATNet-CAM architecture used in the five-seed candidate",
            ha="center", va="top", fontsize=13, fontweight="bold")
    ax.text(5.5, -0.38,
            "Training uses the standard YOLOv5 target assignment and CIoU loss; dynamic-k/Focal-EIoU is an ablation only.",
            ha="center", va="bottom", fontsize=8.8, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def cam_module() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    box(ax, 0.2, 1.75, 1.55, 1.0, "Input feature\nP5, C channels", "#F4F4F4", "#555555", 10)
    ys = [3.45, 1.9, 0.35]
    colors = ["#DCE6F1", "#E2F0D9", "#FCE4D6"]
    edges = ["#4C78A8", "#59A14F", "#F28E2B"]
    dilations = [1, 3, 5]
    for y, face, edge, dilation in zip(ys, colors, edges, dilations):
        box(ax, 2.55, y, 1.8, 0.72, f"3 x 3 Conv\ndilation = {dilation}", face, edge, 9)
        box(ax, 5.05, y, 1.45, 0.72, "1 x 1 Conv", face, edge, 9)
        arrow(ax, (1.77, 2.25), (2.53, y + 0.36), color=edge)
        arrow(ax, (4.37, y + 0.36), (5.03, y + 0.36), color=edge)
        arrow(ax, (6.52, y + 0.36), (7.48, 2.25), color=edge)
    box(ax, 7.5, 1.72, 1.15, 1.06, "Element-wise\nsum", "#FFF2CC", "#B8860B", 9)
    box(ax, 9.05, 1.75, 1.25, 1.0, "Output\nC channels", "#F4F4F4", "#555555", 10)
    arrow(ax, (8.67, 2.25), (9.03, 2.25))
    ax.text(5.25, 4.68, "CAM: multi-dilation context aggregation module",
            ha="center", va="top", fontsize=13, fontweight="bold")
    ax.text(5.25, 0.02,
            "Code path: three Conv(3 x 3, dilation 1/3/5) branches, each projected by Conv(1 x 1), then summed.",
            ha="center", va="bottom", fontsize=8.8, color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "cam_module.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    cam_module()
    print(OUT)
