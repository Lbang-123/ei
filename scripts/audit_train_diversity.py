"""Audit within-training-set perceptual redundancy and build a diverse index.

The physical dataset is left untouched. Only images whose filename starts with
the target prefix are eligible for down-selection. Existing base images are
always retained, and they suppress perceptually redundant target-source frames.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "drowning_10k_multisource_v6"
DEFAULT_OUTPUT = ROOT / "reports" / "drowning_10k_multisource_v6_train_diversity"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["active_drowning", "passive_drowning", "swimming"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=int, default=6)
    parser.add_argument("--target-prefix", default="wang2628_")
    return parser.parse_args()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(
                pixels[offset + column] > pixels[offset + column + 1]
            )
    return value


def label_counts(dataset: Path, image_path: Path) -> Counter[int]:
    label_path = dataset / "labels" / "train" / f"{image_path.stem}.txt"
    counts: Counter[int] = Counter()
    if not label_path.is_file():
        return counts
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields:
            counts[int(fields[0])] += 1
    return counts


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def band_layout(threshold: int) -> list[tuple[int, int]]:
    band_count = threshold + 1
    base_size, remainder = divmod(64, band_count)
    layout: list[tuple[int, int]] = []
    shift = 0
    for band in range(band_count):
        size = base_size + int(band < remainder)
        layout.append((shift, size))
        shift += size
    return layout


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    train_dir = dataset / "images" / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(train_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path
        for path in train_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    hashes: list[int] = []
    for index, image_path in enumerate(images, start=1):
        hashes.append(dhash(image_path))
        if index % 500 == 0 or index == len(images):
            print(f"Hashed {index}/{len(images)}", flush=True)

    layout = band_layout(args.threshold)
    band_keys: list[list[int]] = []
    buckets: list[dict[int, list[int]]] = []
    for shift, size in layout:
        mask = (1 << size) - 1
        keys = [(value >> shift) & mask for value in hashes]
        band_keys.append(keys)
        grouped: dict[int, list[int]] = defaultdict(list)
        for index, key in enumerate(keys):
            grouped[key].append(index)
        buckets.append(grouped)

    union_find = UnionFind(len(images))
    pair_count = 0
    pair_rows: list[dict[str, object]] = []
    for band_index, grouped in enumerate(buckets):
        for members in grouped.values():
            for left_offset, left in enumerate(members):
                for right in members[left_offset + 1 :]:
                    if any(
                        band_keys[earlier][left] == band_keys[earlier][right]
                        for earlier in range(band_index)
                    ):
                        continue
                    distance = (hashes[left] ^ hashes[right]).bit_count()
                    if distance > args.threshold:
                        continue
                    pair_count += 1
                    union_find.union(left, right)
                    if len(pair_rows) < 5000:
                        pair_rows.append(
                            {
                                "distance": distance,
                                "left_image": str(images[left]),
                                "right_image": str(images[right]),
                                "left_is_target": images[left].name.startswith(
                                    args.target_prefix
                                ),
                                "right_is_target": images[right].name.startswith(
                                    args.target_prefix
                                ),
                            }
                        )

    clusters: dict[int, list[int]] = defaultdict(list)
    for index in range(len(images)):
        clusters[union_find.find(index)].append(index)

    selected: set[int] = set()
    target_total = 0
    target_selected = 0
    cluster_rows: list[dict[str, object]] = []
    for members in clusters.values():
        base_members = [
            index
            for index in members
            if not images[index].name.startswith(args.target_prefix)
        ]
        target_members = [
            index for index in members if images[index].name.startswith(args.target_prefix)
        ]
        selected.update(base_members)
        target_total += len(target_members)
        representative: int | None = None
        if target_members and not base_members:
            representative = min(target_members, key=lambda index: images[index].name)
            selected.add(representative)
            target_selected += 1
        if len(members) > 1:
            cluster_rows.append(
                {
                    "cluster_size": len(members),
                    "base_images": len(base_members),
                    "target_images": len(target_members),
                    "target_representative": (
                        str(images[representative]) if representative is not None else ""
                    ),
                    "members": "|".join(str(images[index]) for index in members),
                }
            )

    selected_images = [images[index] for index in sorted(selected)]
    selected_class_counts: Counter[int] = Counter()
    physical_class_counts: Counter[int] = Counter()
    for index, image_path in enumerate(images):
        counts = label_counts(dataset, image_path)
        physical_class_counts.update(counts)
        if index in selected:
            selected_class_counts.update(counts)

    diverse_index = output_dir / "train_diverse.txt"
    diverse_index.write_text(
        "\n".join(path.as_posix() for path in selected_images) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "near_pairs_sample.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "distance",
                "left_image",
                "right_image",
                "left_is_target",
                "right_is_target",
            ],
        )
        writer.writeheader()
        writer.writerows(sorted(pair_rows, key=lambda row: int(row["distance"])))

    with (output_dir / "clusters.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cluster_size",
                "base_images",
                "target_images",
                "target_representative",
                "members",
            ],
        )
        writer.writeheader()
        writer.writerows(
            sorted(cluster_rows, key=lambda row: int(row["cluster_size"]), reverse=True)
        )

    summary = {
        "dataset": str(dataset),
        "threshold": args.threshold,
        "target_prefix": args.target_prefix,
        "physical_train_images": len(images),
        "target_physical_images": target_total,
        "near_pair_count": pair_count,
        "connected_components": len(clusters),
        "redundant_clusters": len(cluster_rows),
        "largest_cluster": max((len(members) for members in clusters.values()), default=0),
        "diverse_train_images": len(selected_images),
        "target_diverse_images": target_selected,
        "physical_instances": {
            CLASS_NAMES[class_id]: physical_class_counts[class_id]
            for class_id in range(3)
        },
        "diverse_instances": {
            CLASS_NAMES[class_id]: selected_class_counts[class_id]
            for class_id in range(3)
        },
        "policy": (
            "All non-target base images are retained. A target-source component "
            "is removed when it is perceptually linked to a base image; otherwise "
            "one lexicographic target representative is retained per component."
        ),
        "train_index": str(diverse_index),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
