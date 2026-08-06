"""Add the expanded Wang et al. balanced subset to the strict Figshare v5 set.

All Wang images are training-only. Exact duplicates already present in the base
dataset are skipped. Near-sequential frames are retained in the physical v6
dataset but remain one training-only source domain; a stricter diversity index
can be generated after the full audit without changing frozen evaluation data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "datasets" / "drowning_2k_plus_figshare_underwater_v5"
DEFAULT_SOURCE = ROOT / "datasets" / "_sources" / "wang_kaikai_balanced_2628"
DEFAULT_OUTPUT = ROOT / "datasets" / "drowning_10k_multisource_v6"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["active_drowning", "passive_drowning", "swimming"]
CLASS_MAP = {0: 2, 1: 2, 2: 0}
SOURCE_NAMES = {0: "swimming", 1: "tread_water", 2: "drowning"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def valid_image(path: Path) -> tuple[bool, str]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        if width <= 0 or height <= 0:
            return False, "non-positive dimensions"
        return True, ""
    except Exception as error:
        return False, f"{type(error).__name__}: {error}"


def map_label(label_path: Path) -> tuple[list[str], list[int], list[int]]:
    output_lines: list[str] = []
    source_classes: list[int] = []
    mapped_classes: list[int] = []
    raw = label_path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise ValueError("empty label")

    for line_number, line in enumerate(raw.splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"line {line_number}: expected 5 fields")
        source_class = int(fields[0])
        if source_class not in CLASS_MAP:
            raise ValueError(f"line {line_number}: unsupported class {source_class}")
        coordinates = [float(value) for value in fields[1:]]
        x_center, y_center, width, height = coordinates
        if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
            raise ValueError(f"line {line_number}: invalid center")
        if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
            raise ValueError(f"line {line_number}: invalid size")
        tolerance = 0.005
        if (
            x_center - width / 2 < -tolerance
            or x_center + width / 2 > 1.0 + tolerance
            or y_center - height / 2 < -tolerance
            or y_center + height / 2 > 1.0 + tolerance
        ):
            raise ValueError(f"line {line_number}: box outside image")
        mapped_class = CLASS_MAP[source_class]
        output_lines.append(
            f"{mapped_class} " + " ".join(f"{value:.8f}" for value in coordinates)
        )
        source_classes.append(source_class)
        mapped_classes.append(mapped_class)
    return output_lines, source_classes, mapped_classes


def count_split(dataset: Path, split: str) -> tuple[int, Counter[int]]:
    images = iter_images(dataset / "images" / split)
    labels = dataset / "labels" / split
    classes: Counter[int] = Counter()
    for image_path in images:
        label_path = labels / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields:
                classes[int(fields[0])] += 1
    return len(images), classes


def main() -> None:
    args = parse_args()
    base = args.base.resolve()
    source = args.source.resolve()
    output = args.output.resolve()
    source_manifest = source / "source_manifest.csv"

    if not base.is_dir():
        raise FileNotFoundError(base)
    if not source_manifest.is_file():
        raise FileNotFoundError(source_manifest)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    shutil.copytree(base, output)

    known_hashes: dict[str, str] = {}
    for split in ("train", "val", "test", "external_val"):
        for image_path in iter_images(output / "images" / split):
            known_hashes[sha256(image_path)] = str(image_path.relative_to(output))

    with source_manifest.open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))

    output_rows: list[dict[str, object]] = []
    added_images = 0
    added_instances: Counter[int] = Counter()
    skipped: Counter[str] = Counter()

    for source_row in source_rows:
        image_path = Path(source_row["local_image"])
        label_path = Path(source_row["local_label"])
        result: dict[str, object] = {
            "source_image": source_row["source_image"],
            "source_label": source_row["source_label"],
            "source_class_id": source_row["source_class_id"],
            "source_class_name": source_row["source_class_name"],
            "output_image": "",
            "sha256": "",
            "mapped_classes": "",
            "box_count": 0,
            "status": "skipped",
            "reason": "",
            "source_url": source_row["source_url"],
            "paper_doi": source_row["paper_doi"],
            "license": source_row["license"],
        }

        if not image_path.is_file() or not label_path.is_file():
            result["reason"] = "missing_source_file"
            skipped["missing_source_file"] += 1
            output_rows.append(result)
            continue

        is_valid, reason = valid_image(image_path)
        if not is_valid:
            result["reason"] = f"invalid_image:{reason}"
            skipped["invalid_image"] += 1
            output_rows.append(result)
            continue

        try:
            mapped_lines, source_classes, mapped_classes = map_label(label_path)
        except Exception as error:
            result["reason"] = f"invalid_label:{error}"
            skipped["invalid_label"] += 1
            output_rows.append(result)
            continue

        image_hash = sha256(image_path)
        result["sha256"] = image_hash
        if image_hash in known_hashes:
            result["reason"] = f"exact_duplicate_of:{known_hashes[image_hash]}"
            skipped["exact_duplicate"] += 1
            output_rows.append(result)
            continue

        output_stem = f"wang2628_{image_path.stem}"
        output_image = output / "images" / "train" / (
            output_stem + image_path.suffix.lower()
        )
        output_label = output / "labels" / "train" / f"{output_stem}.txt"
        if output_image.exists() or output_label.exists():
            raise FileExistsError(f"Name collision for {output_stem}")

        shutil.copy2(image_path, output_image)
        output_label.write_text("\n".join(mapped_lines) + "\n", encoding="utf-8")
        known_hashes[image_hash] = str(output_image.relative_to(output))
        added_images += 1
        added_instances.update(mapped_classes)
        result.update(
            {
                "output_image": str(output_image.relative_to(output)),
                "mapped_classes": ",".join(
                    CLASS_NAMES[class_id] for class_id in sorted(set(mapped_classes))
                ),
                "box_count": len(mapped_lines),
                "status": "added",
                "reason": "",
            }
        )
        output_rows.append(result)

    manifest_path = output / "wang2628_manifest.csv"
    fieldnames = list(output_rows[0])
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    split_counts: dict[str, dict[str, object]] = {}
    for split in ("train", "val", "test", "external_val"):
        images, instances = count_split(output, split)
        split_counts[split] = {
            "images": images,
            "instances": {
                CLASS_NAMES[class_id]: instances[class_id] for class_id in range(3)
            },
        }

    physical_total = sum(
        int(split_counts[split]["images"])
        for split in ("train", "val", "test", "external_val")
    )
    summary = {
        "base": str(base),
        "source": str(source),
        "output": str(output),
        "added_images": added_images,
        "added_instances": {
            CLASS_NAMES[class_id]: added_instances[class_id] for class_id in range(3)
        },
        "skipped": dict(skipped),
        "splits": split_counts,
        "physical_images_total": physical_total,
        "class_map": {
            "swimming": "swimming",
            "tread_water": "swimming",
            "drowning": "active_drowning",
        },
        "source_paper": "https://doi.org/10.3390/app14010200",
        "source_repository": "https://github.com/Wang-Kaikai/drowning-detection-dataset",
        "license_caveat": (
            "The public repository does not declare an explicit dataset license. "
            "Cite the paper/repository and obtain permission before redistribution."
        ),
        "evaluation_policy": (
            "All new Wang images are training-only. Existing v4 val/test and "
            "Figshare external_val remain unchanged."
        ),
    }
    (output / "dataset_info_v6.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    card = f"""# Drowning Dataset v6 - Auditable 10K Multisource Set

- Base: `drowning_2k_plus_figshare_underwater_v5`
- Wang source paper: https://doi.org/10.3390/app14010200
- Wang source repository: https://github.com/Wang-Kaikai/drowning-detection-dataset
- New Wang images added to train: **{added_images}**
- Exact Wang duplicates already present in the base skipped: **{skipped['exact_duplicate']}**
- Physical image total: **{physical_total}**
- Existing validation, frozen test, and Figshare external validation are unchanged.

## Mapping

- Wang `swimming` -> project `swimming`
- Wang `tread water` -> project `swimming`
- Wang `drowning` -> project `active_drowning`

## Important caveat

The Wang repository is public and tied to a peer-reviewed paper, but it does
not declare an explicit dataset license. The paper and repository must be
cited, and permission should be obtained before redistributing the images.
Near-sequential frames are kept only in the training split. Physical image
count and effective diversity must be reported separately after the dHash
audit.
"""
    (output / "DATASET_CARD_V6.md").write_text(card, encoding="utf-8")

    data_path = ROOT / "data" / "drowning_10k_multisource_v6.yaml"
    data_path.write_text(
        "\n".join(
            [
                f"path: {output.as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "nc: 3",
                "names: [active_drowning, passive_drowning, swimming]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    external_path = ROOT / "data" / "drowning_10k_multisource_v6_external.yaml"
    external_path.write_text(
        "\n".join(
            [
                f"path: {output.as_posix()}",
                "train: images/train",
                "val: images/external_val",
                "test: images/external_val",
                "nc: 3",
                "names: [active_drowning, passive_drowning, swimming]",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
