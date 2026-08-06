#!/usr/bin/env python3
"""Build traceable paper tables from the once-opened confirmatory results."""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "reports" / "locked_confirmatory_evaluation"
SUMMARY = EVAL / "summary.json"
BOOTSTRAP = EVAL / "paired_bootstrap.json"
FREEZE = EVAL / "checkpoint_freeze.json"
OUTPUT_DIR = ROOT / "reports" / "submission_results"
OUTPUT_JSON = OUTPUT_DIR / "paper_metrics.json"
OUTPUT_MD = OUTPUT_DIR / "SUBMISSION_RESULTS.md"
MACHINE_CSV = EVAL / "machine_metrics.csv"

METHODS = ("yolov5n", "baseline", "figshare", "multisource", "proposed")
DISPLAY = {
    "yolov5n": "YOLOv5n baseline",
    "baseline": "YOLOv5s reference",
    "figshare": "Figshare adaptation",
    "multisource": "Multi-source adaptation",
    "proposed": "Proposed interpolation",
}
CLASSES = ("active_drowning", "passive_drowning", "swimming")
PRIMARY = (
    "map50",
    "map50_95",
    "active_ap50",
    "active_recall_at_conf_0_25",
)
SPEED_RE = re.compile(
    r"Speed:\s*([0-9.]+)ms pre-process,\s*([0-9.]+)ms inference,\s*"
    r"([0-9.]+)ms NMS per image"
)
MODEL_RE = re.compile(
    r"(?:Model|YOLOv5[ns]) [Ss]ummary:\s*\d+ layers,\s*([0-9,]+) parameters.*?"
    r"([0-9.]+) GFLOPs"
)


def mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def fmt(value: float) -> str:
    return f"{value:.3f}"


def fmt_ms(value: float) -> str:
    return f"{value:.2f}"


def fmt_mean_sd(values: dict[str, float]) -> str:
    return f'{fmt(values["mean"])} ± {fmt(values["std"])}'


def run_result(summary: dict[str, object], method: str, seed: int) -> dict[str, object]:
    return summary["run_results"][f"{method}_seed{seed}"]


def aggregate_all(summary: dict[str, object]) -> dict[str, object]:
    aggregate: dict[str, object] = {}
    for method in METHODS:
        per_seed = [run_result(summary, method, seed) for seed in range(3)]
        aggregate[method] = {
            "precision": mean_sd(
                [
                    statistics.fmean(
                        row["per_class"][class_name]["best_f1_precision"]
                        for class_name in CLASSES
                    )
                    for row in per_seed
                ]
            ),
            "recall": mean_sd(
                [
                    statistics.fmean(
                        row["per_class"][class_name]["best_f1_recall"]
                        for class_name in CLASSES
                    )
                    for row in per_seed
                ]
            ),
            "map50": mean_sd([row["overall"]["map50"] for row in per_seed]),
            "map50_95": mean_sd(
                [row["overall"]["map50_95"] for row in per_seed]
            ),
            "per_class": {
                class_name: {
                    "ap50": mean_sd(
                        [row["per_class"][class_name]["ap50"] for row in per_seed]
                    ),
                    "ap50_95": mean_sd(
                        [
                            row["per_class"][class_name]["ap50_95"]
                            for row in per_seed
                        ]
                    ),
                    "recall_at_conf_0_25": mean_sd(
                        [
                            row["per_class"][class_name][
                                "recall_at_conf_0_25"
                            ]
                            for row in per_seed
                        ]
                    ),
                }
                for class_name in CLASSES
            },
        }
    return aggregate


def parse_efficiency(freeze: dict[str, object]) -> dict[str, object]:
    checkpoint_entries = freeze["checkpoints"]
    efficiency: dict[str, object] = {}
    for method in ("yolov5n", "baseline", "proposed"):
        run_prefix = method
        speed_rows: list[tuple[float, float, float]] = []
        params: list[int] = []
        gflops: list[float] = []
        sizes: list[int] = []
        for seed in range(3):
            run_name = f"{run_prefix}_seed{seed}"
            log = EVAL / f"{run_name}.log"
            raw_log = log.read_bytes()
            log_encoding = (
                "utf-16"
                if raw_log.startswith((b"\xff\xfe", b"\xfe\xff"))
                else "utf-8-sig"
            )
            text = raw_log.decode(log_encoding, errors="replace")
            speed_matches = SPEED_RE.findall(text)
            if len(speed_matches) != 1:
                raise RuntimeError(f"expected one Speed line in {log}, found {len(speed_matches)}")
            speed_rows.append(tuple(float(value) for value in speed_matches[0]))
            model_matches = MODEL_RE.findall(text)
            if model_matches:
                params.append(int(model_matches[-1][0].replace(",", "")))
                gflops.append(float(model_matches[-1][1]))
            sizes.append(int(checkpoint_entries[run_name]["size_bytes"]))
        pre = mean_sd([row[0] for row in speed_rows])
        inf = mean_sd([row[1] for row in speed_rows])
        nms = mean_sd([row[2] for row in speed_rows])
        total_per_seed = [sum(row) for row in speed_rows]
        efficiency[method] = {
            "parameters": params[0] if params and len(set(params)) == 1 else None,
            "gflops": gflops[0] if gflops and len(set(gflops)) == 1 else None,
            "size_mb": mean_sd([value / (1024 * 1024) for value in sizes]),
            "preprocess_ms": pre,
            "inference_ms": inf,
            "nms_ms": nms,
            "end_to_end_fps": mean_sd([1000.0 / value for value in total_per_seed]),
            "seed_measurements": [
                {"preprocess_ms": row[0], "inference_ms": row[1], "nms_ms": row[2]}
                for row in speed_rows
            ],
        }
    return efficiency


def delta_table(aggregate: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for metric in ("map50", "map50_95"):
        result[metric] = (
            aggregate["proposed"][metric]["mean"]
            - aggregate["baseline"][metric]["mean"]
        )
    for class_name in CLASSES:
        for metric in ("ap50", "ap50_95"):
            result[f"{class_name}_{metric}"] = (
                aggregate["proposed"]["per_class"][class_name][metric]["mean"]
                - aggregate["baseline"]["per_class"][class_name][metric]["mean"]
            )
    result["active_recall_at_conf_0_25"] = (
        aggregate["proposed"]["per_class"]["active_drowning"][
            "recall_at_conf_0_25"
        ]["mean"]
        - aggregate["baseline"]["per_class"]["active_drowning"][
            "recall_at_conf_0_25"
        ]["mean"]
    )
    return result


def build_markdown(payload: dict[str, object]) -> str:
    aggregate = payload["aggregate"]
    deltas = payload["delta_proposed_minus_baseline"]
    bootstrap = payload["bootstrap"]["delta_proposed_minus_baseline"]
    gates = payload["gates"]
    gate_text = "PASS" if payload["all_performance_gates_pass"] else "FAIL"
    lines = [
        "# Locked submission results",
        "",
        "Generated only from the frozen checkpoint hashes, saved prediction text files,",
        "and the predeclared statistical protocol. Development/model-selection metrics",
        "are not substituted for these results.",
        "",
        "## Overall confirmatory performance",
        "",
        "| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Active AP@0.5 | Active recall@0.25 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        row = aggregate[method]
        active = row["per_class"]["active_drowning"]
        lines.append(
            f'| {DISPLAY[method]} | {fmt_mean_sd(row["precision"])} | '
            f'{fmt_mean_sd(row["recall"])} | {fmt_mean_sd(row["map50"])} | '
            f'{fmt_mean_sd(row["map50_95"])} | {fmt_mean_sd(active["ap50"])} | '
            f'{fmt_mean_sd(active["recall_at_conf_0_25"])} |'
        )
    lines.extend(
        [
            "",
            "## Proposed minus matched YOLOv5s reference",
            "",
            "| Metric | Mean difference | 95% paired temporal-block CI |",
            "|---|---:|---:|",
        ]
    )
    for metric, label in (
        ("map50", "mAP@0.5"),
        ("map50_95", "mAP@0.5:0.95"),
        ("active_ap50", "Active AP@0.5"),
        ("active_recall_at_conf_0_25", "Active recall@0.25"),
    ):
        delta_key = "active_drowning_ap50" if metric == "active_ap50" else metric
        interval = bootstrap[metric]
        lines.append(
            f'| {label} | {deltas[delta_key]:+.3f} | '
            f'[{interval["ci95_low"]:+.3f}, {interval["ci95_high"]:+.3f}] |'
        )
    lines.extend(
        [
            "",
            "## Per-class AP",
            "",
            "| Class | Reference AP@0.5 | Proposed AP@0.5 | Difference | Reference AP@0.5:0.95 | Proposed AP@0.5:0.95 | Difference |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for class_name in CLASSES:
        reference = aggregate["baseline"]["per_class"][class_name]
        proposed = aggregate["proposed"]["per_class"][class_name]
        lines.append(
            f'| {class_name} | {fmt_mean_sd(reference["ap50"])} | '
            f'{fmt_mean_sd(proposed["ap50"])} | '
            f'{deltas[f"{class_name}_ap50"]:+.3f} | '
            f'{fmt_mean_sd(reference["ap50_95"])} | '
            f'{fmt_mean_sd(proposed["ap50_95"])} | '
            f'{deltas[f"{class_name}_ap50_95"]:+.3f} |'
        )
    lines.extend(
        [
            "",
            "## Efficiency",
            "",
            "| Model | Parameters | GFLOPs | Weight size (MiB) | Preprocess (ms/image) | Inference (ms/image) | NMS (ms/image) | End-to-end FPS |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("yolov5n", "baseline", "proposed"):
        row = payload["efficiency"][method]
        params = f'{row["parameters"]:,}' if row["parameters"] is not None else "n/a"
        gflops = f'{row["gflops"]:.1f}' if row["gflops"] is not None else "n/a"
        lines.append(
            f'| {DISPLAY[method]} | {params} | {gflops} | '
            f'{fmt_mean_sd(row["size_mb"])} | {fmt_mean_sd(row["preprocess_ms"])} | '
            f'{fmt_mean_sd(row["inference_ms"])} | {fmt_mean_sd(row["nms_ms"])} | '
            f'{fmt_mean_sd(row["end_to_end_fps"])} |'
        )
    lines.extend(
        [
            "",
            "## Predeclared performance gate",
            "",
            f"**{gate_text}**",
            "",
        ]
    )
    for name, passed in gates.items():
        lines.append(f'- {name}: {"PASS" if passed else "FAIL"}')
    lines.extend(
        [
            "",
            "Scope: the confidence intervals are conditional on four observed source videos;",
            "active-drowning between-video uncertainty is not estimable from the frozen set.",
            "The test is target-centred and is not a full-scene deployment benchmark.",
            "",
            "## Traceability",
            "",
            f"- machine metrics: `{MACHINE_CSV.relative_to(ROOT).as_posix()}`",
            f"- summary: `{SUMMARY.relative_to(ROOT).as_posix()}`",
            f"- bootstrap: `{BOOTSTRAP.relative_to(ROOT).as_posix()}`",
            f"- checkpoint hashes: `{FREEZE.relative_to(ROOT).as_posix()}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    if OUTPUT_JSON.exists() or OUTPUT_MD.exists():
        raise FileExistsError("submission result outputs already exist; do not overwrite")
    required = (SUMMARY, BOOTSTRAP, FREEZE, MACHINE_CSV)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    bootstrap = json.loads(BOOTSTRAP.read_text(encoding="utf-8"))
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    aggregate = aggregate_all(summary)
    payload = {
        "status": "GENERATED_FROM_LOCKED_RESULTS",
        "aggregate": aggregate,
        "delta_proposed_minus_baseline": delta_table(aggregate),
        "bootstrap": bootstrap,
        "gates": summary["gates"],
        "all_performance_gates_pass": summary["all_performance_gates_pass"],
        "positive_seed_counts": summary["positive_seed_counts"],
        "efficiency": parse_efficiency(freeze),
        "hardware": freeze["inference"]["device"],
        "traceability": {
            "summary": SUMMARY.relative_to(ROOT).as_posix(),
            "machine_metrics": MACHINE_CSV.relative_to(ROOT).as_posix(),
            "bootstrap": BOOTSTRAP.relative_to(ROOT).as_posix(),
            "checkpoint_freeze": FREEZE.relative_to(ROOT).as_posix(),
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text(build_markdown(payload), encoding="utf-8")
    print(OUTPUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
