#!/usr/bin/env python3
"""Materialize a reviewed split manifest without modifying the source dataset."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a clean YOLO dataset from proposed_group_split.csv."
    )
    parser.add_argument("--source", type=Path, default=Path("datasets/drowning"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/data_audit/proposed_group_split.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("datasets/drowning_clean"))
    parser.add_argument(
        "--mode",
        choices=("copy", "hardlink"),
        default="copy",
        help="copy is portable; hardlink saves disk space",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "proposed_split",
        "split_group",
        "image_path",
        "label_path",
    }
    missing = required - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if not rows:
        raise ValueError("Manifest is empty")
    return rows


def transfer(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        os.link(source, destination)


def main() -> None:
    args = parse_args()
    source_root = args.source.resolve()
    manifest_path = args.manifest.resolve()
    output_root = args.output.resolve()
    temporary_root = output_root.with_name(f"{output_root.name}.tmp")

    if output_root.exists():
        raise SystemExit(
            f"Output already exists: {output_root}. Remove it explicitly before rebuilding."
        )
    if temporary_root.exists():
        raise SystemExit(f"Temporary output already exists: {temporary_root}")

    rows = load_manifest(manifest_path)
    group_splits: dict[str, str] = {}
    destination_keys: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()

    for row in rows:
        split = row["proposed_split"]
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unexpected split: {split}")
        group = row["split_group"]
        previous_split = group_splits.setdefault(group, split)
        if previous_split != split:
            raise ValueError(f"Split group {group!r} occurs in multiple splits")

        image_source = source_root / row["image_path"]
        label_source = source_root / row["label_path"]
        if not image_source.is_file() or not label_source.is_file():
            raise FileNotFoundError(f"Missing image or label for {row['image_path']}")
        destination_key = (split, image_source.name.lower())
        if destination_key in destination_keys:
            raise ValueError(f"Destination filename collision: {destination_key}")
        destination_keys.add(destination_key)
        counts[split] += 1

    try:
        for split in ("train", "val", "test"):
            (temporary_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (temporary_root / "labels" / split).mkdir(parents=True, exist_ok=True)

        for row in rows:
            split = row["proposed_split"]
            image_source = source_root / row["image_path"]
            label_source = source_root / row["label_path"]
            transfer(
                image_source,
                temporary_root / "images" / split / image_source.name,
                args.mode,
            )
            transfer(
                label_source,
                temporary_root / "labels" / split / label_source.name,
                args.mode,
            )

        shutil.copy2(manifest_path, temporary_root / "split_manifest.csv")
        metadata = {
            "source": source_root.as_posix(),
            "manifest": manifest_path.as_posix(),
            "mode": args.mode,
            "images": dict(counts),
            "split_groups": len(group_splits),
        }
        (temporary_root / "split_info.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_root.rename(output_root)
    except Exception:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)
        raise

    print(f"Created clean dataset: {output_root}")
    print(f"Images: train={counts['train']}, val={counts['val']}, test={counts['test']}")
    print(f"Leakage-safe split groups: {len(group_splits)}")


if __name__ == "__main__":
    main()
