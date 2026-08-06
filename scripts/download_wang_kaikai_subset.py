#!/usr/bin/env python3
"""Download a deterministic, evenly spaced pure-drowning subset from Wang et al."""

from __future__ import annotations

import argparse
import csv
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABEL_ROOT = ROOT / "datasets" / "_sources" / "wang_kaikai_sparse" / "self-made dataset" / "labels" / "train"
DEFAULT_OUTPUT = ROOT / "datasets" / "_sources" / "wang_kaikai_subset_220"
RAW_ROOT = "https://raw.githubusercontent.com/Wang-Kaikai/drowning-detection-dataset/main/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=220)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--candidate-mode",
        choices=("pure", "mixed", "all"),
        default="pure",
        help="Select images containing only drowning, mixed classes including drowning, or all drowning images.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def class_ids(path: Path) -> list[int]:
    return [int(line.split()[0]) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def evenly_spaced(paths: list[Path], count: int) -> list[Path]:
    if count > len(paths):
        raise ValueError(f"Requested {count}, only {len(paths)} candidates")
    if count == 1:
        return [paths[len(paths) // 2]]
    indices = [round(index * (len(paths) - 1) / (count - 1)) for index in range(count)]
    return [paths[index] for index in indices]


def download(label_path: Path, image_dir: Path, label_dir: Path) -> dict[str, str]:
    image_name = label_path.with_suffix(".jpg").name
    relative = f"self-made dataset/images/train/{image_name}"
    url = RAW_ROOT + urllib.parse.quote(relative, safe="/")
    destination = image_dir / image_name
    destination_label = label_dir / label_path.name
    if not destination.is_file() or destination.stat().st_size == 0:
        request = urllib.request.Request(url, headers={"User-Agent": "Codex research dataset curation"})
        with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if not destination_label.is_file():
        shutil.copy2(label_path, destination_label)
    return {
        "source_image": relative,
        "source_label": f"self-made dataset/labels/train/{label_path.name}",
        "local_image": str(destination.resolve()),
        "local_label": str((label_dir / label_path.name).resolve()),
        "source_classes": "drowning",
        "source_url": "https://github.com/Wang-Kaikai/drowning-detection-dataset",
        "license": "public research dataset; no explicit dataset license in repository",
        "paper_doi": "https://doi.org/10.3390/app14010200",
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    image_dir = output / "images"
    label_dir = output / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    drowning_candidates = [
        path for path in LABEL_ROOT.glob("*.txt") if 2 in set(class_ids(path))
    ]
    if args.candidate_mode == "pure":
        candidates = sorted(path for path in drowning_candidates if set(class_ids(path)) == {2})
    elif args.candidate_mode == "mixed":
        candidates = sorted(path for path in drowning_candidates if set(class_ids(path)) != {2})
    else:
        candidates = sorted(drowning_candidates)
    selected = evenly_spaced(candidates, args.count)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, path, image_dir, label_dir): path for path in selected}
        for number, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if number % 20 == 0:
                print(f"Processed {number}/{len(selected)}", flush=True)
    rows.sort(key=lambda row: row["source_image"])
    with (output / "source_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Downloaded {len(rows)} images to {output}")


if __name__ == "__main__":
    main()
