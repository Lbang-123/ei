"""Materialize v7 candidate replay so YOLOv5 cannot collapse duplicate paths.

YOLOv5's label cache is keyed by image path. Repeating the same path in a text
index is therefore ineffective. This script creates unique hard-linked image
and label paths for every intended v7 replay occurrence, combines them with the
already-materialized v6 replay, and records the correction explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def link_or_copy(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Image path has no images directory component: {image}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-materialized-index", type=Path, required=True)
    parser.add_argument("--v7-dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--v7-repeats", type=int, default=4)
    args = parser.parse_args()

    baseline_index = args.v6_materialized_index.resolve()
    v7_dataset = args.v7_dataset.resolve()
    output_root = args.output_root.resolve()
    report_dir = args.report_dir.resolve()
    yaml_path = args.yaml.resolve()

    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty target: {output_root}")

    baseline = [
        Path(line.strip()).resolve()
        for line in baseline_index.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(baseline) != 10886 or len(set(baseline)) != 10886:
        raise RuntimeError(
            f"Expected 10,886 unique v6 materialized paths, got "
            f"{len(baseline)} lines / {len(set(baseline))} unique"
        )
    for image in baseline:
        if not image.is_file() or not label_path(image).is_file():
            raise RuntimeError(f"Missing v6 materialized pair: {image}")

    candidates = sorted(
        path
        for path in (v7_dataset / "images" / "train").iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.name.startswith(("v7p_", "v7s_"))
    )
    if len(candidates) != 277:
        raise RuntimeError(f"Expected 277 v7 candidates, found {len(candidates)}")

    materialized: list[Path] = []
    method_counts: Counter[str] = Counter()
    for repeat in range(args.v7_repeats):
        for index, image in enumerate(candidates):
            source_label = label_path(image)
            if not source_label.is_file():
                raise RuntimeError(f"Missing v7 label: {source_label}")
            stem = f"v{repeat}_{index:06d}"
            target_image = output_root / "images" / "train" / f"{stem}{image.suffix.lower()}"
            target_label = output_root / "labels" / "train" / f"{stem}.txt"
            method_counts[link_or_copy(image, target_image)] += 1
            method_counts[link_or_copy(source_label, target_label)] += 1
            if sha256(image) != sha256(target_image) or sha256(source_label) != sha256(target_label):
                raise RuntimeError(f"Materialization hash mismatch: {image}")
            materialized.append(target_image)

    combined = baseline + materialized
    expected_total = len(baseline) + len(candidates) * args.v7_repeats
    if len(combined) != expected_total or len(set(combined)) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total:,} unique paths, got "
            f"{len(combined)} / {len(set(combined))}"
        )
    combined_index = report_dir / "train_materialized_v7.txt"
    report_dir.mkdir(parents=True, exist_ok=True)
    combined_index.write_text(
        "\n".join(path.as_posix() for path in combined) + "\n",
        encoding="utf-8",
    )

    yaml_text = (
        f"path: {v7_dataset.as_posix()}\n"
        f"train: {combined_index.as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    summary = {
        "status": "V7_MATERIALIZED_REPLAY_READY_NOT_TRAINED",
        "correction": (
            "Repeated identical text-index paths are collapsed by the YOLOv5 "
            "label cache. The abandoned run completed zero epochs. Candidate "
            "replay is now materialized as unique paths."
        ),
        "v6_materialized_unique_paths": len(baseline),
        "v7_physical_candidates": len(candidates),
        "v7_repeats": args.v7_repeats,
        "v7_materialized_unique_paths": len(materialized),
        "yolov5_effective_epoch_samples": len(combined),
        "v7_effective_fraction": round(len(materialized) / len(combined), 8),
        "combined_index": str(combined_index),
        "combined_index_sha256": sha256(combined_index),
        "materialization_methods_for_images_and_labels": dict(method_counts),
        "data_yaml": str(yaml_path),
        "evaluation_splits_mutated": False,
        "locked_confirmatory_mutated": False,
    }
    materialized_summary = report_dir / "materialized_replay_summary.json"
    materialized_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    original_summary = report_dir / "summary.json"
    if original_summary.is_file():
        physical = json.loads(original_summary.read_text(encoding="utf-8"))
        physical["status"] = "V7_TRAIN_VIEW_READY_WITH_MATERIALIZED_REPLAY_NOT_TRAINED"
        physical["replay_cache_correction"] = summary
        original_summary.write_text(
            json.dumps(physical, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
