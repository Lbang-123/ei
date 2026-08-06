"""Build a leakage-conscious v5 dataset from the verified Figshare v2 archive.

The existing v4 validation and frozen test sets remain unchanged. Figshare's
publisher training split is added to the project training set. Its publisher
validation split is preserved as a separate external underwater evaluation set.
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
DEFAULT_BASE = ROOT / "datasets" / "drowning_2k_plus_dvids_active_v4"
DEFAULT_SOURCE = (
    ROOT / "datasets" / "_sources" / "figshare_underwater_drowning_v2" / "extracted"
)
DEFAULT_OUTPUT = ROOT / "datasets" / "drowning_2k_plus_figshare_underwater_v5"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_MAP = {0: 2, 1: 0, 2: 1}
CLASS_NAMES = ["active_drowning", "passive_drowning", "swimming"]
SOURCE_CLASS_NAMES = ["Swimming", "Struggling", "Drowning"]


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


def find_dataset_root(source: Path) -> Path:
    required = (
        Path("images/train"),
        Path("images/val"),
        Path("labels/train"),
        Path("labels/val"),
    )
    candidates = [source, *sorted(path for path in source.rglob("*") if path.is_dir())]
    for candidate in candidates:
        if all((candidate / relative).is_dir() for relative in required):
            return candidate
    raise FileNotFoundError(f"Could not find images/labels train/val below {source}")


def parse_and_map_label(label_path: Path) -> tuple[list[str], list[int], list[int]]:
    mapped_lines: list[str] = []
    source_classes: list[int] = []
    mapped_classes: list[int] = []

    raw = label_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError("empty label")

    for line_number, line in enumerate(raw.splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"line {line_number}: expected 5 fields, got {len(fields)}")
        source_class = int(fields[0])
        if source_class not in CLASS_MAP:
            raise ValueError(f"line {line_number}: unsupported class {source_class}")
        coordinates = [float(value) for value in fields[1:]]
        x_center, y_center, width, height = coordinates
        if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
            raise ValueError(f"line {line_number}: center outside [0, 1]")
        if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
            raise ValueError(f"line {line_number}: invalid box size")
        tolerance = 0.005
        if (
            x_center - width / 2 < -tolerance
            or x_center + width / 2 > 1.0 + tolerance
            or y_center - height / 2 < -tolerance
            or y_center + height / 2 > 1.0 + tolerance
        ):
            raise ValueError(f"line {line_number}: box extends outside image")

        mapped_class = CLASS_MAP[source_class]
        mapped_lines.append(
            f"{mapped_class} " + " ".join(f"{value:.8f}" for value in coordinates)
        )
        source_classes.append(source_class)
        mapped_classes.append(mapped_class)

    return mapped_lines, source_classes, mapped_classes


def image_is_valid(path: Path) -> tuple[bool, str]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        if width <= 0 or height <= 0:
            return False, "non-positive dimensions"
        return True, ""
    except Exception as error:  # PIL raises several format-specific exceptions.
        return False, f"{type(error).__name__}: {error}"


def iter_images(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def count_split(dataset: Path, split: str) -> tuple[int, Counter[int]]:
    image_directory = dataset / "images" / split
    label_directory = dataset / "labels" / split
    images = iter_images(image_directory) if image_directory.is_dir() else []
    classes: Counter[int] = Counter()
    for image_path in images:
        label_path = label_directory / f"{image_path.stem}.txt"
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

    if not base.is_dir():
        raise FileNotFoundError(base)
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(
            f"{output} already exists; refuse to overwrite a potentially audited dataset"
        )

    source_root = find_dataset_root(source)
    shutil.copytree(base, output)
    (output / "images" / "external_val").mkdir(parents=True, exist_ok=True)
    (output / "labels" / "external_val").mkdir(parents=True, exist_ok=True)

    known_hashes: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for image_path in iter_images(output / "images" / split):
            known_hashes[sha256(image_path)] = str(image_path.relative_to(output))

    manifest_rows: list[dict[str, object]] = []
    added_images: Counter[str] = Counter()
    added_instances: Counter[int] = Counter()
    skipped: Counter[str] = Counter()

    split_map = {"train": "train", "val": "external_val"}
    for source_split, project_split in split_map.items():
        image_directory = source_root / "images" / source_split
        label_directory = source_root / "labels" / source_split
        for image_path in iter_images(image_directory):
            label_path = label_directory / f"{image_path.stem}.txt"
            row: dict[str, object] = {
                "source_split": source_split,
                "project_split": project_split,
                "source_image": str(image_path.relative_to(source_root)),
                "output_image": "",
                "sha256": "",
                "source_classes": "",
                "mapped_classes": "",
                "box_count": 0,
                "status": "skipped",
                "reason": "",
            }

            if not label_path.is_file():
                row["reason"] = "missing_label"
                skipped["missing_label"] += 1
                manifest_rows.append(row)
                continue

            valid, reason = image_is_valid(image_path)
            if not valid:
                row["reason"] = f"invalid_image:{reason}"
                skipped["invalid_image"] += 1
                manifest_rows.append(row)
                continue

            try:
                mapped_lines, source_classes, mapped_classes = parse_and_map_label(label_path)
            except Exception as error:
                row["reason"] = f"invalid_label:{error}"
                skipped["invalid_label"] += 1
                manifest_rows.append(row)
                continue

            image_hash = sha256(image_path)
            row["sha256"] = image_hash
            if image_hash in known_hashes:
                row["reason"] = f"exact_duplicate_of:{known_hashes[image_hash]}"
                skipped["exact_duplicate"] += 1
                manifest_rows.append(row)
                continue

            output_stem = f"figshare_v2_{source_split}_{image_path.stem}"
            output_image = output / "images" / project_split / (
                output_stem + image_path.suffix.lower()
            )
            output_label = output / "labels" / project_split / f"{output_stem}.txt"
            if output_image.exists() or output_label.exists():
                raise FileExistsError(f"Name collision for {output_stem}")

            shutil.copy2(image_path, output_image)
            output_label.write_text("\n".join(mapped_lines) + "\n", encoding="utf-8")
            known_hashes[image_hash] = str(output_image.relative_to(output))

            row.update(
                {
                    "output_image": str(output_image.relative_to(output)),
                    "source_classes": ",".join(
                        SOURCE_CLASS_NAMES[class_id] for class_id in sorted(set(source_classes))
                    ),
                    "mapped_classes": ",".join(
                        CLASS_NAMES[class_id] for class_id in sorted(set(mapped_classes))
                    ),
                    "box_count": len(mapped_lines),
                    "status": "added",
                    "reason": "",
                }
            )
            added_images[project_split] += 1
            added_instances.update(mapped_classes)
            manifest_rows.append(row)

    manifest_path = output / "figshare_v2_manifest.csv"
    fieldnames = [
        "source_split",
        "project_split",
        "source_image",
        "output_image",
        "sha256",
        "source_classes",
        "mapped_classes",
        "box_count",
        "status",
        "reason",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    split_counts: dict[str, dict[str, object]] = {}
    for split in ("train", "val", "test", "external_val"):
        image_count, class_counts = count_split(output, split)
        split_counts[split] = {
            "images": image_count,
            "instances": {
                CLASS_NAMES[class_id]: class_counts[class_id] for class_id in range(3)
            },
        }

    summary = {
        "base": str(base),
        "source_root": str(source_root),
        "output": str(output),
        "source_doi": "10.6084/m9.figshare.29497235.v2",
        "license": "CC BY 4.0",
        "class_map": {
            "Swimming": "swimming",
            "Struggling": "active_drowning",
            "Drowning": "passive_drowning",
        },
        "added_images": dict(added_images),
        "added_instances": {
            CLASS_NAMES[class_id]: added_instances[class_id] for class_id in range(3)
        },
        "skipped": dict(skipped),
        "splits": split_counts,
        "physical_images_total": sum(
            int(split_counts[split]["images"])
            for split in ("train", "val", "test", "external_val")
        ),
        "evaluation_policy": (
            "Existing v4 val/test remain unchanged. Publisher val is external_val "
            "and is excluded from training."
        ),
    }
    (output / "dataset_info_v5.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    card = f"""# Drowning Dataset v5 - Figshare Underwater Expansion

- Base: `drowning_2k_plus_dvids_active_v4`
- Source: https://doi.org/10.6084/m9.figshare.29497235.v2
- License: CC BY 4.0
- Added to training: **{added_images['train']}** images
- Preserved as external underwater validation: **{added_images['external_val']}** images
- Physical image total: **{summary['physical_images_total']}**
- Existing v4 validation and frozen test images are unchanged.

## Class mapping

- Figshare `Swimming` -> project `swimming`
- Figshare `Struggling` -> project `active_drowning`
- Figshare `Drowning` -> project `passive_drowning`

The publisher's validation images are not used for model training. They are
stored under `images/external_val` and `labels/external_val` for a separate
underwater-domain evaluation. Exact byte duplicates are skipped during build.
All mapping decisions and file hashes are recorded in `figshare_v2_manifest.csv`.
"""
    (output / "DATASET_CARD_V5.md").write_text(card, encoding="utf-8")

    data_path = ROOT / "data" / "drowning_2k_plus_figshare_underwater_v5.yaml"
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
    external_path = ROOT / "data" / "drowning_2k_plus_figshare_underwater_v5_external.yaml"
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
