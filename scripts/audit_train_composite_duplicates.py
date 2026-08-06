"""Find high-confidence training near duplicates with pHash plus color MAE.

pHash supplies scale-tolerant candidates. A pair is joined only when its
low-resolution RGB mean absolute error is also small, preventing large uniform
water regions from collapsing unrelated pool and ocean scenes.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "drowning_10k_multisource_v6"
DEFAULT_OUTPUT = ROOT / "reports" / "drowning_10k_multisource_v6_train_composite"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["active_drowning", "passive_drowning", "swimming"]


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


def signature(path: Path) -> tuple[int, np.ndarray]:
    with Image.open(path) as image:
        rgb = np.asarray(
            image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    coefficients = cv2.dct(grayscale)[:8, :8].reshape(-1)
    median = float(np.median(coefficients[1:]))
    bits = coefficients > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value, rgb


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--rgb-mae-threshold", type=float, default=12.0)
    parser.add_argument("--target-prefix", default="wang2628_")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_dir = dataset / "images" / "train"
    images = sorted(
        path
        for path in train_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )

    hashes: list[int] = []
    thumbnails: list[np.ndarray] = []
    for index, image_path in enumerate(images, start=1):
        image_hash, thumbnail = signature(image_path)
        hashes.append(image_hash)
        thumbnails.append(thumbnail)
        if index % 500 == 0 or index == len(images):
            print(f"Signed {index}/{len(images)}", flush=True)
    thumb_array = np.stack(thumbnails).astype(np.int16)

    layout = band_layout(args.phash_threshold)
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
    candidate_count = 0
    confirmed_count = 0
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
                    phash_distance = (hashes[left] ^ hashes[right]).bit_count()
                    if phash_distance > args.phash_threshold:
                        continue
                    candidate_count += 1
                    rgb_mae = float(
                        np.abs(thumb_array[left] - thumb_array[right]).mean()
                    )
                    if rgb_mae > args.rgb_mae_threshold:
                        continue
                    confirmed_count += 1
                    union_find.union(left, right)
                    if len(pair_rows) < 10000:
                        pair_rows.append(
                            {
                                "phash_distance": phash_distance,
                                "rgb_mae": round(rgb_mae, 4),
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
    physical_instances: Counter[int] = Counter()
    selected_instances: Counter[int] = Counter()
    for index, image_path in enumerate(images):
        counts = label_counts(dataset, image_path)
        physical_instances.update(counts)
        if index in selected:
            selected_instances.update(counts)

    index_path = output_dir / "train_composite_diverse.txt"
    index_path.write_text(
        "\n".join(path.as_posix() for path in selected_images) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "confirmed_pairs_sample.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "phash_distance",
                "rgb_mae",
                "left_image",
                "right_image",
                "left_is_target",
                "right_is_target",
            ],
        )
        writer.writeheader()
        writer.writerows(
            sorted(
                pair_rows,
                key=lambda row: (float(row["rgb_mae"]), int(row["phash_distance"])),
            )
        )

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
        "target_prefix": args.target_prefix,
        "phash_threshold": args.phash_threshold,
        "rgb_mae_threshold": args.rgb_mae_threshold,
        "physical_train_images": len(images),
        "target_physical_images": target_total,
        "phash_candidate_pairs": candidate_count,
        "composite_confirmed_pairs": confirmed_count,
        "connected_components": len(clusters),
        "redundant_clusters": len(cluster_rows),
        "largest_cluster": max((len(members) for members in clusters.values()), default=0),
        "composite_diverse_train_images": len(selected_images),
        "target_composite_diverse_images": target_selected,
        "physical_instances": {
            CLASS_NAMES[class_id]: physical_instances[class_id]
            for class_id in range(3)
        },
        "composite_diverse_instances": {
            CLASS_NAMES[class_id]: selected_instances[class_id]
            for class_id in range(3)
        },
        "policy": (
            "All non-target base images are retained. Target-source frames are "
            "clustered only when both pHash distance and RGB thumbnail MAE pass "
            "the configured thresholds."
        ),
        "train_index": str(index_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
