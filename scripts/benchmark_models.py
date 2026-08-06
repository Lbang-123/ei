#!/usr/bin/env python3
"""Benchmark PyTorch checkpoint forward latency and model complexity."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from thop import profile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import DetectMultiBackend
from utils.torch_utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="LABEL=checkpoint.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--precision", nargs="+", choices=("fp32", "fp16"), default=["fp32", "fp16"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "benchmarks" / "paper_models")
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def environment(device: torch.device) -> dict[str, object]:
    driver = None
    if device.type == "cuda":
        try:
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                check=True, capture_output=True, text=True, timeout=10)
            driver = completed.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            driver = None
    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "nvidia_driver_version": driver,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "compute_capability": (list(torch.cuda.get_device_capability(device))
                               if device.type == "cuda" else None),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "input_tensor": "all zeros",
    }


def benchmark(label: str, weights: Path, precision_name: str, args: argparse.Namespace,
              device: torch.device) -> dict[str, object]:
    fp16 = precision_name == "fp16"
    if fp16 and device.type != "cuda":
        raise RuntimeError("FP16 benchmark requires CUDA")
    complexity_backend = DetectMultiBackend(str(weights), device=device, fp16=False, fuse=False)
    complexity_image = torch.zeros(args.batch_size, 3, args.imgsz, args.imgsz,
                                   device=device, dtype=torch.float32)
    params = sum(parameter.numel() for parameter in complexity_backend.model.parameters())
    macs, _ = profile(complexity_backend.model, inputs=(complexity_image,), verbose=False)
    del complexity_backend, complexity_image

    backend = DetectMultiBackend(str(weights), device=device, fp16=fp16, fuse=True)
    dtype = torch.float16 if fp16 else torch.float32
    image = torch.zeros(args.batch_size, 3, args.imgsz, args.imgsz, device=device, dtype=dtype)

    with torch.inference_mode():
        for _ in range(args.warmup):
            backend(image)
        synchronize(device)
        samples = []
        repeat_means = []
        for _ in range(args.repeats):
            repeat_samples = []
            for _ in range(args.iterations):
                start = time.perf_counter()
                backend(image)
                synchronize(device)
                repeat_samples.append((time.perf_counter() - start) * 1000.0)
            repeat_means.append(statistics.fmean(repeat_samples))
            samples.extend(repeat_samples)

    mean_ms = statistics.fmean(samples)
    return {
        "label": label,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "precision": precision_name,
        "batch_size": args.batch_size,
        "imgsz": args.imgsz,
        "warmup_iterations": args.warmup,
        "repeat_blocks": args.repeats,
        "measured_iterations_per_repeat": args.iterations,
        "total_measured_iterations": args.repeats * args.iterations,
        "complexity_scope": "unfused checkpoint architecture",
        "latency_scope": "fused PyTorch model forward only; excludes preprocessing and NMS",
        "parameters": params,
        "gmacs_per_batch": float(macs / 1e9),
        "gflops_per_batch_2x_macs": float(2.0 * macs / 1e9),
        "latency_mean_ms": mean_ms,
        "latency_std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "between_repeat_mean_std_ms": statistics.stdev(repeat_means) if len(repeat_means) > 1 else 0.0,
        "repeat_mean_ms": repeat_means,
        "latency_median_ms": statistics.median(samples),
        "latency_p95_ms": percentile(samples, 95),
        "throughput_images_per_second": args.batch_size * 1000.0 / mean_ms,
    }


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    models = []
    for spec in args.model:
        if "=" not in spec:
            raise SystemExit(f"Invalid --model value: {spec}")
        label, path = spec.split("=", 1)
        weights = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
        if not weights.is_file():
            raise SystemExit(f"Missing checkpoint: {weights}")
        models.append((label, weights))

    rows = [benchmark(label, weights, precision_name, args, device)
            for label, weights in models for precision_name in args.precision]
    environment_data = environment(device)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output / "environment.json").write_text(
        json.dumps(environment_data, indent=2), encoding="utf-8")
    with (output / "benchmark.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# PyTorch Forward Benchmark",
        "",
        f"Generated: {environment_data['generated_at_utc']}",
        "",
        "Protocol: batch 1, 640 x 640 all-zero tensor, 50 warm-up iterations, "
        "3 repeat blocks x 300 measured iterations. Latency covers fused PyTorch forward only "
        "and excludes preprocessing and NMS. Complexity is measured on the unfused checkpoint.",
        "",
        "| Model | Precision | Params | GMACs | GFLOPs (2x MACs) | Mean ms | Between-repeat SD ms | Median ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report.append(
            f"| {row['label']} | {row['precision']} | {row['parameters']} | "
            f"{row['gmacs_per_batch']:.6f} | {row['gflops_per_batch_2x_macs']:.6f} | "
            f"{row['latency_mean_ms']:.4f} | {row['between_repeat_mean_std_ms']:.4f} | "
            f"{row['latency_median_ms']:.4f} | {row['latency_p95_ms']:.4f} |"
        )
    report.extend([
        "",
        "These measurements describe this hardware/software session only and are not "
        "end-to-end alert latency.",
        "",
    ])
    (output / "BENCHMARK_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(output / "benchmark.json")


if __name__ == "__main__":
    main()
