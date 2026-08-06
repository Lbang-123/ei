#!/usr/bin/env python3
"""Audit a YOLO-format drowning dataset and propose a leakage-aware split.

The script is read-only with respect to the dataset. It writes CSV/JSON/Markdown
artifacts that can be reviewed before any files are moved.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUGMENT_RE = re.compile(
    r"_aug(?:flip|brightness|blur|rotate|hsv|noise|combo)_\d+$", re.IGNORECASE
)
ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)
SOURCE_EXTENSION_RE = re.compile(r"_(?:jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)


@dataclass
class ImageRecord:
    split: str
    image_path: str
    label_path: str
    filename: str
    width: int | None
    height: int | None
    sha256: str
    dhash: str
    is_augmented: bool
    original_key: str
    source_group: str
    label_count: int
    class_0: int
    class_1: int
    class_2: int
    label_errors: str

    @property
    def class_counts(self) -> Counter[int]:
        return Counter({0: self.class_0, 1: self.class_1, 2: self.class_2})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit duplicate/leakage risks and propose a grouped dataset split."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/drowning"),
        help="Dataset root containing images/{train,val,test} and labels/...",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/data_audit"),
        help="Directory for generated reports",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VAL", "TEST"),
        default=(0.70, 0.15, 0.15),
        help="Target ratios for the proposed grouped split",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for deterministic tie-breaking"
    )
    parser.add_argument(
        "--near-threshold",
        type=int,
        default=6,
        help="Maximum 64-bit dHash Hamming distance for a near-duplicate candidate",
    )
    return parser.parse_args()


def normalize_ratios(values: Iterable[float]) -> tuple[float, float, float]:
    ratios = tuple(float(value) for value in values)
    if len(ratios) != 3 or any(value <= 0 for value in ratios):
        raise ValueError("--ratios must contain three positive numbers")
    total = sum(ratios)
    return tuple(value / total for value in ratios)  # type: ignore[return-value]


def strip_augmentation(stem: str) -> str:
    return AUGMENT_RE.sub("", stem)


def source_group_from_stem(stem: str) -> str:
    """Recover a conservative source group from a Roboflow-style filename."""
    stem = strip_augmentation(stem)
    stem = ROBOFLOW_HASH_RE.sub("", stem)
    stem = SOURCE_EXTENSION_RE.sub("", stem)
    normalized = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    # Extracted YouTube frames use names such as yt-Sp1Mtuxiego-0033. Keeping
    # the frame number would leak adjacent frames across dataset splits, so all
    # frames from one video are assigned to a single source group.
    if normalized.startswith("yt_"):
        normalized = re.sub(r"_\d{3,6}$", "", normalized)
    return normalized or stem.lower()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(image: Image.Image) -> int:
    grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    if hasattr(grayscale, "get_flattened_data"):
        pixels = list(grayscale.get_flattened_data())
    else:  # Pillow < 12 compatibility
        pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            value = (value << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return value


def parse_label(path: Path) -> tuple[Counter[int], list[str]]:
    counts: Counter[int] = Counter()
    errors: list[str] = []
    if not path.exists():
        return counts, ["missing_label"]

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line_{line_number}:expected_5_fields")
            continue
        try:
            class_id = int(float(parts[0]))
            x, y, width, height = (float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"line_{line_number}:non_numeric")
            continue
        if class_id not in {0, 1, 2}:
            errors.append(f"line_{line_number}:class_{class_id}_out_of_range")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            errors.append(f"line_{line_number}:invalid_box")
        if x - width / 2 < -1e-6 or x + width / 2 > 1 + 1e-6:
            errors.append(f"line_{line_number}:box_outside_x")
        if y - height / 2 < -1e-6 or y + height / 2 > 1 + 1e-6:
            errors.append(f"line_{line_number}:box_outside_y")
        counts[class_id] += 1
    return counts, errors


def collect_records(dataset: Path) -> tuple[list[ImageRecord], list[str]]:
    records: list[ImageRecord] = []
    global_errors: list[str] = []
    for split in ("train", "val", "test"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.exists():
            global_errors.append(f"missing_directory:{image_dir.as_posix()}")
            continue
        for image_path in sorted(
            path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        ):
            relative_image = image_path.relative_to(dataset).as_posix()
            label_path = label_dir / f"{image_path.stem}.txt"
            relative_label = label_path.relative_to(dataset).as_posix()
            counts, label_errors = parse_label(label_path)
            width: int | None = None
            height: int | None = None
            dhash = ""
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
                    dhash = f"{difference_hash(image):016x}"
            except (OSError, UnidentifiedImageError) as exc:
                label_errors.append(f"unreadable_image:{type(exc).__name__}")

            original_stem = strip_augmentation(image_path.stem)
            records.append(
                ImageRecord(
                    split=split,
                    image_path=relative_image,
                    label_path=relative_label,
                    filename=image_path.name,
                    width=width,
                    height=height,
                    sha256=sha256_file(image_path),
                    dhash=dhash,
                    is_augmented=original_stem != image_path.stem,
                    original_key=original_stem.lower(),
                    source_group=source_group_from_stem(image_path.stem),
                    label_count=sum(counts.values()),
                    class_0=counts[0],
                    class_1=counts[1],
                    class_2=counts[2],
                    label_errors=";".join(label_errors),
                )
            )

        if label_dir.exists():
            image_stems = {
                path.stem.lower()
                for path in image_dir.iterdir()
                if path.suffix.lower() in IMAGE_SUFFIXES
            }
            for label_path in label_dir.glob("*.txt"):
                if label_path.stem.lower() not in image_stems:
                    global_errors.append(
                        f"orphan_label:{label_path.relative_to(dataset).as_posix()}"
                    )
    return records, global_errors


def grouped_cross_split_values(
    records: list[ImageRecord], attribute: str
) -> dict[str, list[ImageRecord]]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[getattr(record, attribute)].append(record)
    return {
        value: members
        for value, members in groups.items()
        if len({member.split for member in members}) > 1
    }


def find_near_duplicates(
    records: list[ImageRecord], threshold: int
) -> list[dict[str, object]]:
    originals = [record for record in records if not record.is_augmented and record.dhash]
    pairs: list[dict[str, object]] = []
    hash_values = [int(record.dhash, 16) for record in originals]
    for left_index, left in enumerate(originals):
        for right_index in range(left_index + 1, len(originals)):
            right = originals[right_index]
            if left.split == right.split:
                continue
            distance = (hash_values[left_index] ^ hash_values[right_index]).bit_count()
            if distance <= threshold:
                pairs.append(
                    {
                        "distance": distance,
                        "left_split": left.split,
                        "left_image": left.image_path,
                        "right_split": right.split,
                        "right_image": right.image_path,
                        "same_source_group": left.source_group == right.source_group,
                    }
                )
    return sorted(pairs, key=lambda item: (int(item["distance"]), str(item["left_image"])))


def propose_grouped_split(
    records: list[ImageRecord],
    ratios: tuple[float, float, float],
    seed: int,
    near_pairs: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Assign source/near-duplicate groups while balancing images and classes."""
    originals = [record for record in records if not record.is_augmented]
    parent = {record.source_group: record.source_group for record in originals}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        first, second = sorted((left_root, right_root))
        parent[second] = first

    path_to_group = {record.image_path: record.source_group for record in originals}
    for pair in near_pairs:
        left_group = path_to_group.get(str(pair["left_image"]))
        right_group = path_to_group.get(str(pair["right_image"]))
        if left_group and right_group:
            union(left_group, right_group)

    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in originals:
        groups[find(record.source_group)].append(record)

    split_names = ("train", "val", "test")
    total_images = len(originals)
    total_classes = Counter()
    for record in originals:
        total_classes.update(record.class_counts)

    targets = {
        split: {
            "images": total_images * ratio,
            "classes": {class_id: total_classes[class_id] * ratio for class_id in range(3)},
        }
        for split, ratio in zip(split_names, ratios)
    }
    current = {
        split: {"images": 0, "classes": Counter()} for split in split_names
    }

    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)

    def group_priority(item: tuple[str, list[ImageRecord]]) -> tuple[float, int]:
        _, members = item
        counts = Counter()
        for member in members:
            counts.update(member.class_counts)
        rarity = sum(counts[class_id] / max(total_classes[class_id], 1) for class_id in range(3))
        return rarity, len(members)

    group_items.sort(key=group_priority, reverse=True)
    assignment: dict[str, str] = {}
    for group_name, members in group_items:
        group_classes = Counter()
        for member in members:
            group_classes.update(member.class_counts)

        candidate_scores: list[tuple[float, float, str]] = []
        for split in split_names:
            objective = 0.0
            for evaluated_split in split_names:
                add_group = evaluated_split == split
                projected_images = current[evaluated_split]["images"] + (
                    len(members) if add_group else 0
                )
                image_error = (
                    projected_images - targets[evaluated_split]["images"]
                ) / max(targets[evaluated_split]["images"], 1)
                objective += 2 * image_error**2
                for class_id in range(3):
                    projected_class = current[evaluated_split]["classes"][class_id] + (
                        group_classes[class_id] if add_group else 0
                    )
                    class_error = (
                        projected_class
                        - targets[evaluated_split]["classes"][class_id]
                    ) / max(targets[evaluated_split]["classes"][class_id], 1)
                    objective += class_error**2
            candidate_scores.append((objective, rng.random(), split))

        selected = min(candidate_scores)[2]
        assignment[group_name] = selected
        current[selected]["images"] += len(members)
        current[selected]["classes"].update(group_classes)

    group_statistics: dict[str, tuple[int, Counter[int]]] = {}
    for group_name, members in groups.items():
        counts: Counter[int] = Counter()
        for member in members:
            counts.update(member.class_counts)
        group_statistics[group_name] = (len(members), counts)

    def one_split_objective(split: str) -> float:
        image_error = (
            current[split]["images"] - targets[split]["images"]
        ) / max(targets[split]["images"], 1)
        score = 2 * image_error**2
        for class_id in range(3):
            class_error = (
                current[split]["classes"][class_id]
                - targets[split]["classes"][class_id]
            ) / max(targets[split]["classes"][class_id], 1)
            score += class_error**2
        return score

    # Greedy construction can strand a large video in a suboptimal split.
    # Coordinate descent repairs such assignments without ever breaking a
    # source/near-duplicate group apart.
    for _ in range(5000):
        best_move: tuple[str, str, str] | None = None
        best_delta = -1e-12
        split_group_counts = Counter(assignment.values())
        for group_name, source_split in assignment.items():
            if split_group_counts[source_split] <= 1:
                continue
            image_count, class_counts = group_statistics[group_name]
            before = one_split_objective(source_split)
            for destination_split in split_names:
                if destination_split == source_split:
                    continue
                before_pair = before + one_split_objective(destination_split)
                current[source_split]["images"] -= image_count
                current[destination_split]["images"] += image_count
                current[source_split]["classes"].subtract(class_counts)
                current[destination_split]["classes"].update(class_counts)
                after_pair = one_split_objective(source_split) + one_split_objective(
                    destination_split
                )
                current[destination_split]["classes"].subtract(class_counts)
                current[source_split]["classes"].update(class_counts)
                current[destination_split]["images"] -= image_count
                current[source_split]["images"] += image_count
                delta = after_pair - before_pair
                if delta < best_delta:
                    best_delta = delta
                    best_move = (group_name, source_split, destination_split)
        if best_move is None:
            break
        group_name, source_split, destination_split = best_move
        image_count, class_counts = group_statistics[group_name]
        current[source_split]["images"] -= image_count
        current[destination_split]["images"] += image_count
        current[source_split]["classes"].subtract(class_counts)
        current[destination_split]["classes"].update(class_counts)
        assignment[group_name] = destination_split

    manifest: list[dict[str, object]] = []
    for record in sorted(originals, key=lambda item: item.image_path):
        split_group = find(record.source_group)
        manifest.append(
            {
                "proposed_split": assignment[split_group],
                "current_split": record.split,
                "source_group": record.source_group,
                "split_group": split_group,
                "image_path": record.image_path,
                "label_path": record.label_path,
                "class_0": record.class_0,
                "class_1": record.class_1,
                "class_2": record.class_2,
            }
        )
    return manifest


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        path.write_text("", encoding="utf-8")
        return
    columns = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def split_stats(records: list[ImageRecord], originals_only: bool = False) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    selected = [record for record in records if not originals_only or not record.is_augmented]
    for split in ("train", "val", "test"):
        members = [record for record in selected if record.split == split]
        stats[split] = {
            "images": len(members),
            "class_0": sum(record.class_0 for record in members),
            "class_1": sum(record.class_1 for record in members),
            "class_2": sum(record.class_2 for record in members),
        }
    return stats


def proposed_stats(manifest: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        members = [row for row in manifest if row["proposed_split"] == split]
        stats[split] = {
            "images": len(members),
            "class_0": sum(int(row["class_0"]) for row in members),
            "class_1": sum(int(row["class_1"]) for row in members),
            "class_2": sum(int(row["class_2"]) for row in members),
        }
    return stats


def markdown_table(stats: dict[str, dict[str, int]]) -> str:
    lines = [
        "| 划分 | 图片 | active_drowning | passive_drowning | swimming |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        row = stats[split]
        lines.append(
            f"| {split} | {row['images']} | {row['class_0']} | "
            f"{row['class_1']} | {row['class_2']} |"
        )
    return "\n".join(lines)


def create_report(summary: dict[str, object]) -> str:
    issue_count = int(summary["label_issue_images"])
    global_issue_count = int(summary["global_issue_count"])
    exact_count = int(summary["cross_split_exact_hash_groups"])
    source_count = int(summary["cross_split_source_groups"])
    near_count = int(summary["cross_split_near_duplicate_pairs"])
    status = "需要先修复数据问题" if any(
        (issue_count, global_issue_count, exact_count, source_count, near_count)
    ) else "未发现自动检查可识别的跨集合泄漏"

    return f"""# 溺水检测数据集审计报告

生成方式：`python scripts/audit_dataset.py`

## 结论

**{status}。** 本报告不会移动或修改原始数据。感知哈希结果只是疑似重复候选，需要人工查看 `near_duplicate_pairs.csv` 后确认。

## 当前数据

### 包含离线增强图

{markdown_table(summary['current_stats'])}

### 仅原始图

{markdown_table(summary['current_original_stats'])}

- 总图片数：{summary['total_images']}
- 原始图片数：{summary['original_images']}
- 离线增强图片数：{summary['augmented_images']}
- 有标注格式问题的图片：{issue_count}
- 孤立标注或目录问题：{global_issue_count}

## 泄漏风险

- 跨集合完全相同文件哈希组：{exact_count}
- 跨集合来源名称组：{source_count}
- 跨集合近重复候选对（dHash 阈值 {summary['near_threshold']}）：{near_count}
- 建议划分后仍然跨集合的近重复候选对：{summary['proposed_cross_split_near_duplicate_pairs']}

“来源名称组”来自文件名中 Roboflow 哈希之前的部分。它能发现部分同源图片，但无法替代原始视频 ID、人物 ID 或拍摄场景 ID。若要形成论文级数据划分，仍应补充真实来源元数据。

## 建议的分组划分

建议清单只包含原始图片，离线增强图不进入验证集和测试集；训练增强应在训练加载器中在线完成。同一视频的帧和近重复候选会联合为一个不可拆分的 `split_group`。

{markdown_table(summary['proposed_stats'])}

目标比例：train={summary['ratios'][0]:.2%}，val={summary['ratios'][1]:.2%}，test={summary['ratios'][2]:.2%}。

## 输出文件

- `image_manifest.csv`：全部图片、哈希、分组、类别和标注错误。
- `exact_duplicate_groups.csv`：跨集合完全重复文件。
- `source_group_conflicts.csv`：跨集合来源名称冲突。
- `near_duplicate_pairs.csv`：需要人工复核的近重复候选。
- `proposed_group_split.csv`：不含离线增强图的建议划分。
- `audit_summary.json`：机器可读汇总。

## 论文实验使用原则

1. 人工复核近重复候选，并补充真实的视频、人物和场景 ID。
2. 确认划分后冻结测试集，后续调参只看验证集。
3. 不把同一原图的离线增强版本计为独立样本。
4. 论文中同时报告原始图片数、目标实例数、来源和分组划分规则。
"""


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ratios = normalize_ratios(args.ratios)

    records, global_errors = collect_records(dataset)
    if not records:
        raise SystemExit(f"No images found under {dataset}")

    exact_groups = grouped_cross_split_values(records, "sha256")
    source_conflicts = grouped_cross_split_values(
        [record for record in records if not record.is_augmented], "source_group"
    )
    near_pairs = find_near_duplicates(records, args.near_threshold)
    proposed_manifest = propose_grouped_split(records, ratios, args.seed, near_pairs)

    proposed_by_path = {
        str(row["image_path"]): str(row["proposed_split"])
        for row in proposed_manifest
    }
    proposed_cross_split_near_pairs = sum(
        proposed_by_path.get(str(pair["left_image"]))
        != proposed_by_path.get(str(pair["right_image"]))
        for pair in near_pairs
    )

    record_rows = [asdict(record) for record in records]
    write_csv(output_dir / "image_manifest.csv", record_rows)

    exact_rows: list[dict[str, object]] = []
    for digest, members in sorted(exact_groups.items()):
        for member in members:
            exact_rows.append(
                {"sha256": digest, "split": member.split, "image_path": member.image_path}
            )
    write_csv(
        output_dir / "exact_duplicate_groups.csv",
        exact_rows,
        ["sha256", "split", "image_path"],
    )

    source_rows: list[dict[str, object]] = []
    for source_group, members in sorted(source_conflicts.items()):
        for member in members:
            source_rows.append(
                {
                    "source_group": source_group,
                    "split": member.split,
                    "image_path": member.image_path,
                }
            )
    write_csv(
        output_dir / "source_group_conflicts.csv",
        source_rows,
        ["source_group", "split", "image_path"],
    )
    write_csv(
        output_dir / "near_duplicate_pairs.csv",
        near_pairs,
        [
            "distance",
            "left_split",
            "left_image",
            "right_split",
            "right_image",
            "same_source_group",
        ],
    )
    write_csv(output_dir / "proposed_group_split.csv", proposed_manifest)

    summary: dict[str, object] = {
        "dataset": dataset.as_posix(),
        "seed": args.seed,
        "ratios": ratios,
        "near_threshold": args.near_threshold,
        "total_images": len(records),
        "original_images": sum(not record.is_augmented for record in records),
        "augmented_images": sum(record.is_augmented for record in records),
        "label_issue_images": sum(bool(record.label_errors) for record in records),
        "global_issue_count": len(global_errors),
        "global_issues": global_errors,
        "cross_split_exact_hash_groups": len(exact_groups),
        "cross_split_source_groups": len(source_conflicts),
        "cross_split_near_duplicate_pairs": len(near_pairs),
        "proposed_cross_split_near_duplicate_pairs": proposed_cross_split_near_pairs,
        "current_stats": split_stats(records),
        "current_original_stats": split_stats(records, originals_only=True),
        "proposed_stats": proposed_stats(proposed_manifest),
    }
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "REPORT.md").write_text(create_report(summary), encoding="utf-8")

    print(f"Audited {len(records)} images ({summary['original_images']} originals).")
    print(f"Report: {output_dir / 'REPORT.md'}")
    print(
        "Cross-split risks: "
        f"exact={len(exact_groups)}, source_groups={len(source_conflicts)}, "
        f"near_pairs={len(near_pairs)}"
    )


if __name__ == "__main__":
    main()
