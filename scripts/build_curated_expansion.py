#!/usr/bin/env python3
"""Build a non-destructive training expansion from reviewed staging data.

The canonical validation and test sets are copied unchanged. External samples
are added only to training, and sequential source groups are capped so raw frame
count cannot dominate effective scene diversity.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, default=ROOT / "datasets" / "drowning_clean")
    parser.add_argument("--staging-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "drowning_plus_mibugi_v1")
    parser.add_argument("--data-yaml", type=Path, default=ROOT / "data" / "drowning_plus_mibugi_v1.yaml")
    parser.add_argument("--max-per-source-group", type=int, default=5)
    parser.add_argument("--mode", choices=("copy", "hardlink"), default="hardlink")
    return parser.parse_args()


def source_group(original_image: str) -> str:
    stem = Path(original_image).stem
    stem = ROBOFLOW_HASH_RE.sub("", stem)
    stem = re.sub(r"_(?:jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)
    group = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    group = re.sub(r"((?:_mp4|_mov))_\d{1,6}$", r"\1", group)
    group = re.sub(r"(_wa)\d{3,6}$", r"\1", group)
    group = re.sub(r"(_\d{6})_\d{1,3}$", r"\1", group)
    session_patterns = (
        (r"^img_(\d{8}).*$", r"img_\1"),
        (r"^output\d+(?:_\d+)?$", "output"),
        (r"^images_?\d+.*$", "images"),
        (r"^screenshot_(\d{4}_\d{2}_\d{2}).*$", r"screenshot_\1"),
        (r"^screenshot_?\d+.*$", "screenshot"),
        (r"^qq_.*$", "qq"),
        (r"^youtube_?\d+.*$", "youtube"),
        (r"^whatsapp_video_(\d{4}_\d{2}_\d{2})_at_(\d{1,2})_(\d{2}).*$", r"whatsapp_video_\1_at_\2_\3"),
        (r"^video_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}).*$", r"video_\1"),
    )
    for pattern, replacement in session_patterns:
        if re.match(pattern, group):
            group = re.sub(pattern, replacement, group)
            break
    return group or Path(original_image).stem.lower()


def select_spread(rows: list[dict[str, str]], cap: int) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: row["original_image"].lower())
    if len(ordered) <= cap:
        return ordered
    if cap == 1:
        return [ordered[len(ordered) // 2]]
    indices = {round(index * (len(ordered) - 1) / (cap - 1)) for index in range(cap)}
    return [ordered[index] for index in sorted(indices)]


def transfer(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        os.link(source, destination)


def count_label_instances(path: Path, counts: Counter[int]) -> None:
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            counts[int(line.split()[0])] += 1


def main() -> None:
    args = parse_args()
    canonical = args.canonical.resolve()
    output = args.output.resolve()
    temporary = output.with_name(f"{output.name}.tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Output or temporary directory already exists: {output}")
    if args.max_per_source_group < 1:
        raise ValueError("--max-per-source-group must be positive")

    with args.staging_manifest.resolve().open(encoding="utf-8-sig", newline="") as handle:
        staged = list(csv.DictReader(handle))
    accepted = [row for row in staged if row["status"] == "accepted"]
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in accepted:
        grouped[source_group(row["original_image"])].append(row)
    selected = []
    for group, rows in sorted(grouped.items()):
        for row in select_spread(rows, args.max_per_source_group):
            selected.append((group, row))

    manifest_rows: list[dict[str, str]] = []
    image_counts: Counter[str] = Counter()
    instance_counts: Counter[int] = Counter()
    try:
        for split in ("train", "val", "test"):
            for image_path in sorted((canonical / "images" / split).iterdir()):
                if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                label_path = canonical / "labels" / split / f"{image_path.stem}.txt"
                if not label_path.is_file():
                    raise FileNotFoundError(label_path)
                transfer(image_path, temporary / "images" / split / image_path.name, args.mode)
                transfer(label_path, temporary / "labels" / split / label_path.name, args.mode)
                image_counts[split] += 1
                count_label_instances(label_path, instance_counts)
                manifest_rows.append({
                    "split": split,
                    "origin": "canonical",
                    "source_group": "",
                    "source_url": "",
                    "license": "",
                    "image": f"images/{split}/{image_path.name}",
                    "label": f"labels/{split}/{label_path.name}",
                    "original_split": split,
                })

        destination_names = {path.name.lower() for path in (temporary / "images" / "train").iterdir()}
        for group, row in selected:
            image_path = Path(row["staged_image"])
            label_path = Path(row["staged_label"])
            if not image_path.is_file() or not label_path.is_file():
                raise FileNotFoundError(f"Missing staged pair: {image_path}")
            if image_path.name.lower() in destination_names:
                raise ValueError(f"Filename collision: {image_path.name}")
            destination_names.add(image_path.name.lower())
            transfer(image_path, temporary / "images" / "train" / image_path.name, args.mode)
            transfer(label_path, temporary / "labels" / "train" / label_path.name, args.mode)
            image_counts["train"] += 1
            count_label_instances(label_path, instance_counts)
            manifest_rows.append({
                "split": "train",
                "origin": row["source_name"],
                "source_group": group,
                "source_url": row["source_url"],
                "license": row["license"],
                "image": f"images/train/{image_path.name}",
                "label": f"labels/train/{label_path.name}",
                "original_split": row["original_split"],
            })

        manifest_path = temporary / "expansion_manifest.csv"
        with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
            writer.writeheader()
            writer.writerows(manifest_rows)
        metadata = {
            "canonical": str(canonical),
            "staging_manifest": str(args.staging_manifest.resolve()),
            "max_per_external_source_group": args.max_per_source_group,
            "external_accepted_before_cap": len(accepted),
            "external_source_groups": len(grouped),
            "external_selected_after_cap": len(selected),
            "image_counts": dict(image_counts),
            "instance_counts": {
                "active_drowning": instance_counts[0],
                "passive_drowning": instance_counts[1],
                "swimming": instance_counts[2],
            },
            "canonical_validation_and_test_unchanged": True,
        }
        (temporary / "expansion_info.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.rename(output)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    data_yaml = (
        "# Canonical data plus a source-capped CC BY 4.0 external training expansion\n"
        f"path: {output.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        "nc: 3\nnames:\n"
        "  0: active_drowning\n  1: passive_drowning\n  2: swimming\n"
    )
    args.data_yaml.resolve().write_text(data_yaml, encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
