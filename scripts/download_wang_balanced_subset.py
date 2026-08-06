#!/usr/bin/env python3
"""Download a deterministic class-balanced subset of the Wang et al. dataset.

The three source classes are swimming, tread water, and drowning. Swimming and
treading-water controls are kept with drowning frames from the same capture
domain so a downstream model cannot learn pool or camera identity as a shortcut.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
LABEL_ROOT = ROOT / "datasets" / "_sources" / "wang_kaikai_sparse" / "self-made dataset" / "labels" / "train"
REUSE_ROOTS = (
    ROOT / "datasets" / "_sources" / "wang_kaikai_balanced_660",
    ROOT / "datasets" / "_sources" / "wang_kaikai_subset_220",
)
DEFAULT_OUTPUT = ROOT / "datasets" / "_sources" / "wang_kaikai_balanced_660"
RAW_ROOT = "https://raw.githubusercontent.com/Wang-Kaikai/drowning-detection-dataset/main/"
SOURCE_NAMES = {0: "swimming", 1: "tread_water", 2: "drowning"}
TARGET_MAPPING = {0: "swimming", 1: "swimming", 2: "active_drowning_reviewed_source_mapping"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=220)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def class_ids(path: Path) -> set[int]:
    return {
        int(line.split()[0])
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    }


def evenly_spaced(paths: list[Path], count: int) -> list[Path]:
    if count > len(paths):
        raise ValueError(f"Requested {count}, only {len(paths)} pure-class candidates")
    if count == 1:
        return [paths[len(paths) // 2]]
    indices = sorted({round(index * (len(paths) - 1) / (count - 1)) for index in range(count)})
    if len(indices) != count:
        raise AssertionError("Even spacing produced duplicate indices")
    return [paths[index] for index in indices]


def download_url(url: str, destination: Path, retries: int = 4) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Codex research dataset curation"})
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            if temporary.stat().st_size == 0:
                raise IOError("Downloaded an empty file")
            with Image.open(temporary) as image:
                image.verify()
            with Image.open(temporary) as image:
                image.load()
            temporary.replace(destination)
            return
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt + 1 == retries:
                raise
            time.sleep(2 ** attempt)


def valid_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False


def materialize(label_path: Path, source_class: int, output: Path) -> dict[str, str]:
    image_name = label_path.with_suffix(".jpg").name
    relative_image = f"self-made dataset/images/train/{image_name}"
    image_destination = output / "images" / image_name
    label_destination = output / "labels" / label_path.name
    image_destination.parent.mkdir(parents=True, exist_ok=True)
    label_destination.parent.mkdir(parents=True, exist_ok=True)

    if not valid_image(image_destination):
        image_destination.unlink(missing_ok=True)
        reusable_image = next(
            (
                root / "images" / image_name
                for root in REUSE_ROOTS
                if valid_image(root / "images" / image_name)
            ),
            None,
        )
        if reusable_image is None:
            url = RAW_ROOT + urllib.parse.quote(relative_image, safe="/")
            download_url(url, image_destination)
        else:
            os.link(reusable_image, image_destination)
    if not label_destination.is_file():
        reusable_label = next(
            (
                root / "labels" / label_path.name
                for root in REUSE_ROOTS
                if (root / "labels" / label_path.name).is_file()
            ),
            label_path,
        )
        os.link(reusable_label, label_destination)

    return {
        "source_image": relative_image,
        "source_label": f"self-made dataset/labels/train/{label_path.name}",
        "local_image": str(image_destination.resolve()),
        "local_label": str(label_destination.resolve()),
        "source_class_id": str(source_class),
        "source_class_name": SOURCE_NAMES[source_class],
        "target_mapping": TARGET_MAPPING[source_class],
        "source_url": "https://github.com/Wang-Kaikai/drowning-detection-dataset",
        "license": "public research dataset; no explicit dataset license in repository",
        "paper_doi": "https://doi.org/10.3390/app14010200",
        "selection": "deterministic_even_spacing_within_pure_source_class",
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    selected: list[tuple[Path, int]] = []
    available: dict[int, int] = {}
    for source_class in SOURCE_NAMES:
        candidates = sorted(path for path in LABEL_ROOT.glob("*.txt") if class_ids(path) == {source_class})
        available[source_class] = len(candidates)
        selected.extend((path, source_class) for path in evenly_spaced(candidates, args.per_class))

    rows: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(materialize, path, source_class, output): (path, source_class)
            for path, source_class in selected
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if completed % 50 == 0 or completed == len(futures):
                print(f"Processed {completed}/{len(futures)}", flush=True)

    rows.sort(key=lambda row: (int(row["source_class_id"]), row["source_image"]))
    with (output / "source_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "available_pure_source_images": {SOURCE_NAMES[key]: value for key, value in available.items()},
        "selected_per_class": args.per_class,
        "selected_total": len(rows),
        "mapping": {SOURCE_NAMES[key]: value for key, value in TARGET_MAPPING.items()},
        "drowning_mapping_requires_documented_behavior_definition": True,
        "license_caveat": "No explicit repository license; cite the paper and request permission before archival redistribution.",
    }
    import json

    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
