#!/usr/bin/env python3
"""Validate and summarize independent model-benchmark sessions."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--baseline", default="yolov5n")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "runs" / "benchmarks" / "paper_models_v2_summary")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    args = parse_args()
    session_rows: dict[str, dict[tuple[str, str], dict[str, object]]] = {}
    input_hashes: dict[str, str] = {}
    for raw_path in args.sessions:
        session = raw_path.resolve()
        path = session / "benchmark.json" if session.is_dir() else session
        if not path.is_file():
            raise SystemExit(f"Missing benchmark JSON: {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        keyed = {(str(row["label"]), str(row["precision"])): row for row in rows}
        if len(keyed) != len(rows):
            raise SystemExit(f"Duplicate model/precision row in {path}")
        session_rows[path.parent.name] = keyed
        input_hashes[str(path)] = sha256(path)

    key_sets = [set(rows) for rows in session_rows.values()]
    if any(keys != key_sets[0] for keys in key_sets[1:]):
        raise SystemExit("Benchmark sessions do not contain identical model/precision keys")
    keys = sorted(key_sets[0])
    sessions = list(session_rows)
    summary: dict[str, object] = {
        "status": "pass",
        "session_count": len(sessions),
        "sessions": sessions,
        "input_sha256": input_hashes,
        "rows": [],
        "paired_vs_baseline": [],
    }

    for label, precision in keys:
        rows = [session_rows[session][(label, precision)] for session in sessions]
        structural = {(int(row["parameters"]), float(row["gmacs_per_batch"]),
                       str(row["weights_sha256"])) for row in rows}
        if len(structural) != 1:
            raise SystemExit(f"Structural mismatch across sessions for {label}/{precision}")
        means = [float(row["latency_mean_ms"]) for row in rows]
        medians = [float(row["latency_median_ms"]) for row in rows]
        p95s = [float(row["latency_p95_ms"]) for row in rows]
        item = {
            "label": label,
            "precision": precision,
            "parameters": int(rows[0]["parameters"]),
            "gmacs_per_batch": float(rows[0]["gmacs_per_batch"]),
            "gflops_per_batch_2x_macs": float(rows[0]["gflops_per_batch_2x_macs"]),
            "session_mean_ms": dict(zip(sessions, means)),
            "mean_of_session_means_ms": statistics.fmean(means),
            "session_mean_sd_ms": statistics.stdev(means) if len(means) > 1 else 0.0,
            "range_of_session_means_ms": [min(means), max(means)],
            "mean_of_session_medians_ms": statistics.fmean(medians),
            "mean_of_session_p95_ms": statistics.fmean(p95s),
        }
        summary["rows"].append(item)

        if label != args.baseline:
            baseline_means = [
                float(session_rows[session][(args.baseline, precision)]["latency_mean_ms"])
                for session in sessions
            ]
            differences = [value - baseline
                           for value, baseline in zip(means, baseline_means)]
            relative = [100.0 * difference / baseline
                        for difference, baseline in zip(differences, baseline_means)]
            summary["paired_vs_baseline"].append({
                "label": label,
                "precision": precision,
                "baseline": args.baseline,
                "difference_ms_by_session": dict(zip(sessions, differences)),
                "mean_difference_ms": statistics.fmean(differences),
                "relative_difference_percent_by_session": dict(zip(sessions, relative)),
                "mean_relative_difference_percent": statistics.fmean(relative),
            })

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark_session_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# Independent-Session Benchmark Summary",
        "",
        f"Input audit: PASS. Sessions: {len(sessions)}. Each session used 3 x 300 measured "
        "iterations after 50 warm-up iterations.",
        "",
        "| Model | Precision | Params | GMACs | GFLOPs (2x MACs) | Session means (ms) | Mean +/- session SD (ms) | Mean p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        values = ", ".join(f"{value:.4f}" for value in row["session_mean_ms"].values())
        report.append(
            f"| {row['label']} | {row['precision']} | {row['parameters']} | "
            f"{row['gmacs_per_batch']:.6f} | {row['gflops_per_batch_2x_macs']:.6f} | "
            f"{values} | {row['mean_of_session_means_ms']:.4f} +/- "
            f"{row['session_mean_sd_ms']:.4f} | {row['mean_of_session_p95_ms']:.4f} |"
        )
    report.extend([
        "", "## Paired Difference from YOLOv5n", "",
        "| Model | Precision | Mean difference (ms) | Mean relative difference |",
        "|---|---:|---:|---:|",
    ])
    for row in summary["paired_vs_baseline"]:
        report.append(
            f"| {row['label']} | {row['precision']} | {row['mean_difference_ms']:+.4f} | "
            f"{row['mean_relative_difference_percent']:+.2f}% |"
        )
    report.extend([
        "",
        "Latency is fused PyTorch forward only on this machine. It excludes preprocessing, NMS, "
        "tracking, temporal logic, display, and alert delivery, so it is not end-to-end latency.",
        "",
    ])
    (output / "BENCHMARK_SESSION_SUMMARY.md").write_text(
        "\n".join(report), encoding="utf-8")
    print(output / "BENCHMARK_SESSION_SUMMARY.md")


if __name__ == "__main__":
    main()
