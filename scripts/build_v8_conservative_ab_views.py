"""Build conservative A/B training views for the v8 semantic-clean experiment.

The two views share the same physical candidate pool and differ in exactly one
replay decision:

* A: legacy_base 2x, Wang 1x, v7_frozen 4x, safe Figshare reps 1x.
* B: as A, except passive-containing legacy_base images are 3x.

Optional manually reviewed packages can be supplied repeatedly with
``--manual-dataset ROOT``.  Each package must contain parallel ``images`` and
``labels`` trees, every label must be non-empty and class 1 only, and every
manual image must be SHA-256 unique against the candidate pool and all other
manual packages.

The builder is train-only.  It verifies the single fixed development-val pair,
materializes unique replay paths, and does not start training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
SOURCE_NAMES = {0: "Swimming", 1: "Struggling", 2: "Drowning"}
SAFE_SOURCE_MAP = {0: 2, 1: 0}
FIGSHARE_PREFIX = "figshare_v2_"

EXPECTED_V7_TRAIN_IMAGES = 9167
EXPECTED_OLD_FIGSHARE_IMAGES = 4488
EXPECTED_NONFIG_IMAGES = 4679
EXPECTED_GROUP_IMAGES = {
    "legacy_base": 1996,
    "wang_kaikai": 2406,
    "v7_frozen": 277,
}
EXPECTED_LEGACY_PASSIVE_IMAGES = 419
EXPECTED_SAFE_FIGSHARE = {0: 38, 1: 61}

EXPECTED_VAL_IMAGES = 183
EXPECTED_VAL_LABELS = 183
EXPECTED_VAL_IMAGE_SHA256 = (
    "68716C5794EBC9679140CC0B7F8B8C1EDCF66F5616FFC479D291B03233A90660"
)
EXPECTED_VAL_LABEL_SHA256 = (
    "40BBEE5B1B386DD702EF3FBF78E541E4C9440D9689E3323360BB6251C087C69F"
)


@dataclass
class Unit:
    unit_id: str
    origin_kind: str
    source_group: str
    production_group: str
    image: Path
    label: Path
    rows: list[tuple[int, list[str]]]
    image_sha256: str
    source_label_sha256: str
    manual_package: str = ""
    publisher_split: str = ""
    publisher_source_class: int | None = None
    representative_frame_id: int | None = None

    @property
    def has_passive(self) -> bool:
        return any(class_id == 1 for class_id, _ in self.rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def files_under(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def manifest_digest(root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = files_under(root)
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper(), len(files)


def fixed_val_snapshot(v7: Path) -> dict[str, object]:
    image_hash, image_count = manifest_digest(v7 / "images" / "val")
    label_hash, label_count = manifest_digest(v7 / "labels" / "val")
    exact = (
        image_count == EXPECTED_VAL_IMAGES
        and label_count == EXPECTED_VAL_LABELS
        and image_hash == EXPECTED_VAL_IMAGE_SHA256
        and label_hash == EXPECTED_VAL_LABEL_SHA256
    )
    return {
        "images": image_count,
        "labels": label_count,
        "image_manifest_sha256": image_hash,
        "label_manifest_sha256": label_hash,
        "expected_images": EXPECTED_VAL_IMAGES,
        "expected_labels": EXPECTED_VAL_LABELS,
        "expected_image_manifest_sha256": EXPECTED_VAL_IMAGE_SHA256,
        "expected_label_manifest_sha256": EXPECTED_VAL_LABEL_SHA256,
        "exact_match": exact,
    }


def fast_inventory(roots: tuple[Path, ...]) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    for root in roots:
        for path in files_under(root):
            stat = path.stat()
            record = (
                f"{root.name}/{path.relative_to(root).as_posix()}\0"
                f"{stat.st_size}\0{stat.st_mtime_ns}\n"
            )
            digest.update(record.encode("utf-8"))
            count += 1
    return digest.hexdigest().upper(), count


def image_files(root: Path, recursive: bool = False) -> list[Path]:
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def parse_label(path: Path) -> list[tuple[int, list[str]]]:
    rows: list[tuple[int, list[str]]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise RuntimeError(f"Invalid YOLO row at {path}:{line_number}: {line!r}")
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise RuntimeError(
                f"Non-numeric YOLO row at {path}:{line_number}: {line!r}"
            ) from exc
        if class_id not in PROJECT_NAMES:
            raise RuntimeError(f"Unexpected class {class_id} at {path}:{line_number}")
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            raise RuntimeError(f"Out-of-range box at {path}:{line_number}")
        if coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
            raise RuntimeError(f"Non-positive box at {path}:{line_number}")
        rows.append((class_id, parts[1:]))
    if not rows:
        raise RuntimeError(f"Empty label is forbidden: {path}")
    return rows


def rows_to_text(rows: list[tuple[int, list[str]]]) -> str:
    return "".join(f"{class_id} {' '.join(values)}\n" for class_id, values in rows)


def safe_token(text: str, limit: int = 56) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return (token or "item")[:limit]


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def materialize_image(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy2"


def ensure_within(root: Path, path: Path, description: str) -> Path:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise RuntimeError(f"{description} escapes its root: {resolved_path}")
    return resolved_path


def load_frozen_groups(manifest: Path) -> dict[str, str]:
    if not manifest.is_file():
        raise RuntimeError(f"Missing frozen provenance manifest: {manifest}")
    mapping: dict[str, str] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            image_name = Path(row["frozen_image"]).name
            if image_name in mapping:
                raise RuntimeError(f"Duplicate frozen image in manifest: {image_name}")
            mapping[image_name] = row.get("production_group", "unknown") or "unknown"
    if len(mapping) != EXPECTED_GROUP_IMAGES["v7_frozen"]:
        raise RuntimeError(
            f"Expected {EXPECTED_GROUP_IMAGES['v7_frozen']} frozen rows, found {len(mapping)}"
        )
    return mapping


def classify_nonfig_group(
    image_name: str, frozen_groups: dict[str, str]
) -> tuple[str, str]:
    if image_name in frozen_groups:
        return "v7_frozen", frozen_groups[image_name]
    if image_name.startswith("wang2628_"):
        return "wang_kaikai", "wang_kaikai"
    return "legacy_base", "legacy_base"


def load_v7_nonfig_units(
    v7: Path, frozen_groups: dict[str, str]
) -> tuple[list[Unit], dict[str, object]]:
    train_images = image_files(v7 / "images" / "train")
    if len(train_images) != EXPECTED_V7_TRAIN_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_V7_TRAIN_IMAGES} v7 train images, found {len(train_images)}"
        )
    excluded = [
        image
        for image in train_images
        if image.name.lower().startswith(FIGSHARE_PREFIX)
    ]
    retained = [image for image in train_images if image not in excluded]
    if len(excluded) != EXPECTED_OLD_FIGSHARE_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_OLD_FIGSHARE_IMAGES} old Figshare images, found {len(excluded)}"
        )
    if len(retained) != EXPECTED_NONFIG_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_NONFIG_IMAGES} retained images, found {len(retained)}"
        )

    units: list[Unit] = []
    group_counts: Counter[str] = Counter()
    for image in retained:
        label = v7 / "labels" / "train" / f"{image.stem}.txt"
        if not label.is_file():
            raise RuntimeError(f"Missing v7 train label: {label}")
        rows = parse_label(label)
        source_group, production_group = classify_nonfig_group(
            image.name, frozen_groups
        )
        group_counts[source_group] += 1
        units.append(
            Unit(
                unit_id="",
                origin_kind="v7_non_figshare",
                source_group=source_group,
                production_group=production_group,
                image=image.resolve(),
                label=label.resolve(),
                rows=rows,
                image_sha256=sha256(image),
                source_label_sha256=sha256(label),
            )
        )

    if dict(group_counts) != EXPECTED_GROUP_IMAGES:
        raise RuntimeError(
            f"Non-Figshare group counts changed: {dict(group_counts)}"
        )
    legacy_passive = sum(
        unit.source_group == "legacy_base" and unit.has_passive for unit in units
    )
    if legacy_passive != EXPECTED_LEGACY_PASSIVE_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_LEGACY_PASSIVE_IMAGES} passive legacy images, "
            f"found {legacy_passive}"
        )
    return units, {
        "v7_train_images": len(train_images),
        "old_figshare_images_excluded": len(excluded),
        "nonfig_images_retained": len(retained),
        "nonfig_group_images": dict(sorted(group_counts.items())),
        "legacy_passive_images": legacy_passive,
    }


def load_safe_figshare_units(
    figshare_root: Path,
    representative_manifest: Path,
    occupied_hashes: dict[str, list[str]],
) -> tuple[list[Unit], dict[str, object]]:
    payload = json.loads(representative_manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("Representative manifest must be keyed by source class")

    accepted: list[Unit] = []
    accepted_counts: Counter[int] = Counter()
    representative_rows = 0
    publisher_val_rows = 0
    drowning_rows = 0
    for key, values in sorted(payload.items(), key=lambda item: int(item[0])):
        source_class = int(key)
        if source_class not in SOURCE_NAMES or not isinstance(values, list):
            raise RuntimeError(f"Invalid representative entry: {key!r}")
        for raw in values:
            representative_rows += 1
            if int(raw["class_id"]) != source_class:
                raise RuntimeError(f"Representative class mismatch: {raw}")
            split = str(raw["split"])
            if split == "val":
                publisher_val_rows += 1
            elif split != "train":
                raise RuntimeError(f"Unexpected publisher split: {split}")
            if source_class == 2:
                drowning_rows += 1
            if split != "train" or source_class not in SAFE_SOURCE_MAP:
                continue

            image_relative = Path(str(raw["image"]))
            label_relative = Path(str(raw["label"]))
            image_parts = image_relative.as_posix().split("/")
            label_parts = label_relative.as_posix().split("/")
            if image_parts[:2] != ["images", "train"]:
                raise RuntimeError(f"Accepted image is not publisher train: {image_relative}")
            if label_parts[:2] != ["labels", "train"]:
                raise RuntimeError(f"Accepted label is not publisher train: {label_relative}")
            image = ensure_within(
                figshare_root, figshare_root / image_relative, "Figshare image"
            )
            label = ensure_within(
                figshare_root, figshare_root / label_relative, "Figshare label"
            )
            if not image.is_file() or not label.is_file():
                raise RuntimeError(f"Missing accepted Figshare pair: {image}, {label}")
            source_rows = parse_label(label)
            if any(class_id != source_class for class_id, _ in source_rows):
                raise RuntimeError(f"Figshare label class mismatch: {label}")
            mapped_rows = [
                (SAFE_SOURCE_MAP[class_id], coordinates)
                for class_id, coordinates in source_rows
            ]
            image_hash = sha256(image)
            declared_hash = str(raw["sha256"]).upper()
            if image_hash != declared_hash:
                raise RuntimeError(f"Figshare representative hash mismatch: {image}")
            if image_hash in occupied_hashes:
                raise RuntimeError(
                    "Safe Figshare representative duplicates an admitted source: "
                    f"{image} == {occupied_hashes[image_hash]}"
                )
            occupied_hashes[image_hash] = [image.as_posix()]
            accepted_counts[source_class] += 1
            accepted.append(
                Unit(
                    unit_id="",
                    origin_kind="figshare_safe_representative",
                    source_group="figshare_safe_representative",
                    production_group="figshare_underwater_publisher_train",
                    image=image,
                    label=label,
                    rows=mapped_rows,
                    image_sha256=image_hash,
                    source_label_sha256=sha256(label),
                    publisher_split=split,
                    publisher_source_class=source_class,
                    representative_frame_id=int(raw["frame_id"]),
                )
            )

    if dict(accepted_counts) != EXPECTED_SAFE_FIGSHARE:
        raise RuntimeError(
            f"Safe representative counts changed: {dict(accepted_counts)}"
        )
    return accepted, {
        "representative_rows": representative_rows,
        "publisher_val_rows_seen_in_metadata": publisher_val_rows,
        "publisher_val_materialized": 0,
        "drowning_representative_rows_quarantined": drowning_rows,
        "drowning_materialized_as_passive": 0,
        "accepted_source_class_counts": {
            SOURCE_NAMES[class_id]: accepted_counts[class_id]
            for class_id in sorted(accepted_counts)
        },
        "accepted_total": len(accepted),
    }


def load_manual_units(
    roots: list[Path], occupied_hashes: dict[str, list[str]]
) -> tuple[list[Unit], list[dict[str, object]]]:
    units: list[Unit] = []
    packages: list[dict[str, object]] = []
    resolved_roots: set[Path] = set()
    for package_index, raw_root in enumerate(roots, start=1):
        root = raw_root.resolve()
        if root in resolved_roots:
            raise RuntimeError(f"Manual package supplied more than once: {root}")
        resolved_roots.add(root)
        images_root = root / "images"
        labels_root = root / "labels"
        if not images_root.is_dir() or not labels_root.is_dir():
            raise RuntimeError(
                f"Manual package needs images/ and labels/ directories: {root}"
            )
        images = image_files(images_root, recursive=True)
        if not images:
            raise RuntimeError(f"Manual package has no images: {root}")

        expected_labels: set[Path] = set()
        package_hashes: set[str] = set()
        package_instances = 0
        group = f"manual_{package_index:02d}_{safe_token(root.name, 36)}"
        for image in images:
            relative = image.relative_to(images_root)
            label = labels_root / relative.with_suffix(".txt")
            expected_labels.add(label.resolve())
            if not label.is_file():
                raise RuntimeError(f"Manual image has no label: {image}")
            rows = parse_label(label)
            if any(class_id != 1 for class_id, _ in rows):
                raise RuntimeError(
                    f"Manual packages must contain class 1 only: {label}"
                )
            image_hash = sha256(image)
            if image_hash in package_hashes:
                raise RuntimeError(f"Duplicate image SHA inside manual package: {image}")
            package_hashes.add(image_hash)
            if image_hash in occupied_hashes:
                raise RuntimeError(
                    f"Manual image SHA duplicates an admitted image: {image}; "
                    f"existing={occupied_hashes[image_hash]}"
                )
            occupied_hashes[image_hash] = [image.resolve().as_posix()]
            package_instances += len(rows)
            units.append(
                Unit(
                    unit_id="",
                    origin_kind="manual_confirmed_passive",
                    source_group=group,
                    production_group=root.name,
                    image=image.resolve(),
                    label=label.resolve(),
                    rows=rows,
                    image_sha256=image_hash,
                    source_label_sha256=sha256(label),
                    manual_package=root.as_posix(),
                )
            )

        extra_labels = []
        for label in labels_root.rglob("*.txt"):
            if label.name.lower() == "classes.txt":
                continue
            if label.resolve() not in expected_labels:
                extra_labels.append(label)
        if extra_labels:
            raise RuntimeError(
                f"Manual labels without images in {root}: {extra_labels[:10]}"
            )
        packages.append(
            {
                "package": root.as_posix(),
                "source_group": group,
                "images": len(images),
                "passive_instances": package_instances,
                "all_labels_nonempty": True,
                "all_instances_class_1": True,
                "image_sha_duplicates": 0,
                "repeats": 1,
            }
        )
    return units, packages


def count_classes(units: list[Unit], repeats: dict[str, int]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for unit in units:
        counts.update(
            {
                class_id: sum(row_class == class_id for row_class, _ in unit.rows)
                * repeats[unit.unit_id]
                for class_id in PROJECT_NAMES
            }
        )
    return counts


def named_counts(counter: Counter[int]) -> dict[str, int]:
    return {PROJECT_NAMES[class_id]: int(counter[class_id]) for class_id in PROJECT_NAMES}


def view_repeats(view: str, units: list[Unit]) -> dict[str, int]:
    repeats: dict[str, int] = {}
    for unit in units:
        if unit.origin_kind in {
            "figshare_safe_representative",
            "manual_confirmed_passive",
        }:
            value = 1
        elif unit.source_group == "wang_kaikai":
            value = 1
        elif unit.source_group == "v7_frozen":
            value = 4
        elif unit.source_group == "legacy_base":
            value = 3 if view == "B" and unit.has_passive else 2
        else:
            raise RuntimeError(f"No replay policy for {unit.source_group}")
        repeats[unit.unit_id] = value
    return repeats


def make_yaml(v7: Path, train_index: Path) -> str:
    return "\n".join(
        [
            f"path: {v7.as_posix()}",
            f"train: {train_index.as_posix()}",
            "val: images/val",
            "nc: 3",
            "names: [active_drowning, passive_drowning, swimming]",
            "",
        ]
    )


def materialize_view(
    *,
    view: str,
    units: list[Unit],
    repeats: dict[str, int],
    output: Path,
    report: Path,
    yaml_path: Path,
    v7: Path,
) -> dict[str, object]:
    images_out = output / "images" / "train"
    labels_out = output / "labels" / "train"
    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)
    report.mkdir(parents=True)

    provenance: list[dict[str, object]] = []
    train_paths: list[str] = []
    methods: Counter[str] = Counter()
    effective_groups: Counter[str] = Counter()
    names_seen: set[str] = set()
    for unit in units:
        label_text = rows_to_text(unit.rows)
        class_ids = sorted({class_id for class_id, _ in unit.rows})
        for repeat_index in range(repeats[unit.unit_id]):
            stem = (
                f"{unit.unit_id}_{safe_token(unit.source_group, 32)}_"
                f"{unit.image_sha256[:12]}__r{repeat_index:02d}"
            )
            destination_image = images_out / f"{stem}{unit.image.suffix.lower()}"
            destination_label = labels_out / f"{stem}.txt"
            if destination_image.name in names_seen:
                raise RuntimeError(f"Materialized filename collision: {destination_image}")
            names_seen.add(destination_image.name)
            method = materialize_image(unit.image, destination_image)
            destination_label.write_text(label_text, encoding="utf-8")
            methods[f"image_{method}"] += 1
            methods["label_semantic_copy"] += 1
            effective_groups[unit.source_group] += 1
            train_paths.append(destination_image.resolve().as_posix())
            provenance.append(
                {
                    "effective_index": len(provenance),
                    "view": view,
                    "unit_id": unit.unit_id,
                    "repeat_index": repeat_index,
                    "origin_kind": unit.origin_kind,
                    "source_group": unit.source_group,
                    "production_group": unit.production_group,
                    "source_image": unit.image.as_posix(),
                    "source_label": unit.label.as_posix(),
                    "source_image_sha256": unit.image_sha256,
                    "source_label_sha256": unit.source_label_sha256,
                    "materialized_image": destination_image.resolve().as_posix(),
                    "materialized_label": destination_label.resolve().as_posix(),
                    "class_ids": ";".join(map(str, class_ids)),
                    "class_names": ";".join(PROJECT_NAMES[x] for x in class_ids),
                    "instances": len(unit.rows),
                    "manual_package": unit.manual_package,
                    "publisher_split": unit.publisher_split,
                    "publisher_source_class": (
                        ""
                        if unit.publisher_source_class is None
                        else unit.publisher_source_class
                    ),
                    "representative_frame_id": (
                        ""
                        if unit.representative_frame_id is None
                        else unit.representative_frame_id
                    ),
                }
            )

    index_path = report / f"train_materialized_v8_{view.lower()}.txt"
    index_path.write_text(
        "".join(f"{path}\n" for path in train_paths), encoding="utf-8"
    )
    provenance_path = report / "provenance.csv"
    provenance_fields = [
        "effective_index",
        "view",
        "unit_id",
        "repeat_index",
        "origin_kind",
        "source_group",
        "production_group",
        "source_image",
        "source_label",
        "source_image_sha256",
        "source_label_sha256",
        "materialized_image",
        "materialized_label",
        "class_ids",
        "class_names",
        "instances",
        "manual_package",
        "publisher_split",
        "publisher_source_class",
        "representative_frame_id",
    ]
    write_csv(provenance_path, provenance, provenance_fields)
    yaml_text = make_yaml(v7, index_path.resolve())
    yaml_path.write_text(yaml_text, encoding="utf-8")
    yaml_keys = {
        line.split(":", 1)[0].strip()
        for line in yaml_text.splitlines()
        if ":" in line
    }

    materialized_images = image_files(images_out)
    materialized_labels = sorted(labels_out.glob("*.txt"))
    output_labels_valid = True
    try:
        for label in materialized_labels:
            parse_label(label)
    except RuntimeError:
        output_labels_valid = False
    expected_samples = sum(repeats.values())
    checks = {
        "effective_paths_unique": len(train_paths) == len(set(train_paths)),
        "materialized_counts_match_index": (
            len(materialized_images)
            == len(materialized_labels)
            == len(train_paths)
            == expected_samples
        ),
        "materialized_stems_match": (
            {path.stem for path in materialized_images}
            == {path.stem for path in materialized_labels}
        ),
        "materialized_labels_valid": output_labels_valid,
        "development_yaml_train_val_only": yaml_keys
        == {"path", "train", "val", "nc", "names"},
        "training_not_started_by_builder": True,
    }
    return {
        "view": view,
        "output_root": output.as_posix(),
        "report_root": report.as_posix(),
        "train_index": index_path.as_posix(),
        "train_index_sha256": sha256(index_path),
        "provenance": provenance_path.as_posix(),
        "yaml": yaml_path.as_posix(),
        "yaml_sha256": sha256(yaml_path),
        "physical_units": len(units),
        "effective_samples": expected_samples,
        "physical_class_instances": named_counts(
            count_classes(units, {unit.unit_id: 1 for unit in units})
        ),
        "effective_class_instances": named_counts(count_classes(units, repeats)),
        "effective_source_group_samples": dict(sorted(effective_groups.items())),
        "materialization_methods": dict(sorted(methods.items())),
        "checks": checks,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Build isolated conservative A/B training views; validate only the "
            "fixed development val and never launch training."
        )
    )
    parser.add_argument(
        "--source-v7",
        type=Path,
        default=project_root / "datasets" / "drowning_10k_multisource_v7",
        help="Immutable v7 dataset root.",
    )
    parser.add_argument(
        "--figshare-root",
        type=Path,
        default=(
            project_root
            / "datasets"
            / "_staging"
            / "figshare_underwater_drowning_v2"
            / "extracted"
            / "datasets"
        ),
        help="Publisher dataset root used only for safe train representatives.",
    )
    parser.add_argument(
        "--representative-manifest",
        type=Path,
        default=(
            project_root
            / "reports"
            / "data_expansion_v7_review"
            / "figshare_underwater_v2"
            / "representative_manifest.json"
        ),
        help="Audited representative manifest.",
    )
    parser.add_argument(
        "--frozen-manifest",
        type=Path,
        default=(
            project_root
            / "reports"
            / "data_expansion_v7_review"
            / "v7_trainable_candidates_frozen_v1"
            / "frozen_manifest.csv"
        ),
        help="Provenance used to identify the 277 v7_frozen images.",
    )
    parser.add_argument(
        "--manual-dataset",
        type=Path,
        action="append",
        default=[],
        metavar="ROOT",
        help=(
            "Repeatable reviewed package with parallel images/ and labels/ "
            "trees; all non-empty annotations must be class 1."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            project_root
            / "datasets"
            / "_generated"
            / "drowning_v8_conservative_ab_views"
        ),
        help="New parent directory for materialized A and B views.",
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=project_root / "reports" / "drowning_v8_conservative_ab_views",
        help="New parent directory for A/B reports.",
    )
    parser.add_argument(
        "--yaml-dir",
        type=Path,
        default=project_root / "data",
        help="Directory for the two development YAML files.",
    )
    args = parser.parse_args()

    v7 = args.source_v7.resolve()
    figshare_root = args.figshare_root.resolve()
    representative_manifest = args.representative_manifest.resolve()
    frozen_manifest = args.frozen_manifest.resolve()
    output_root = args.output_root.resolve()
    report_root = args.report_root.resolve()
    yaml_dir = args.yaml_dir.resolve()
    yaml_paths = {
        "A": yaml_dir / "drowning_v8_conservative_a_development.yaml",
        "B": yaml_dir / "drowning_v8_conservative_b_development.yaml",
    }

    for required in (v7, figshare_root, representative_manifest, frozen_manifest):
        if not required.exists():
            raise RuntimeError(f"Required input does not exist: {required}")
    for target in (output_root, report_root, *yaml_paths.values()):
        if target.exists():
            raise RuntimeError(f"Refusing to overwrite existing output: {target}")

    val_before = fixed_val_snapshot(v7)
    if not val_before["exact_match"]:
        raise RuntimeError("Fixed development val does not match its frozen contract")
    train_inventory_before = fast_inventory(
        (v7 / "images" / "train", v7 / "labels" / "train")
    )

    frozen_groups = load_frozen_groups(frozen_manifest)
    nonfig_units, v7_audit = load_v7_nonfig_units(v7, frozen_groups)
    occupied_hashes: dict[str, list[str]] = {}
    preexisting_duplicate_hashes: dict[str, list[str]] = {}
    for unit in nonfig_units:
        paths = occupied_hashes.setdefault(unit.image_sha256, [])
        paths.append(unit.image.as_posix())
        if len(paths) > 1:
            preexisting_duplicate_hashes[unit.image_sha256] = list(paths)

    figshare_units, figshare_audit = load_safe_figshare_units(
        figshare_root, representative_manifest, occupied_hashes
    )
    manual_units, manual_audit = load_manual_units(
        list(args.manual_dataset), occupied_hashes
    )
    units = nonfig_units + figshare_units + manual_units
    for index, unit in enumerate(units):
        unit.unit_id = f"u{index:05d}"

    physical_group_counts = Counter(unit.source_group for unit in units)
    manual_count = len(manual_units)
    repeats_by_view = {
        view: view_repeats(view, units) for view in ("A", "B")
    }
    expected_samples = {
        "A": 7605 + manual_count,
        "B": 8024 + manual_count,
    }
    for view in ("A", "B"):
        actual = sum(repeats_by_view[view].values())
        if actual != expected_samples[view]:
            raise RuntimeError(
                f"View {view} replay count changed: expected "
                f"{expected_samples[view]}, got {actual}"
            )

    # No output directory is created until every source and replay invariant
    # above has passed.
    output_root.mkdir(parents=True)
    report_root.mkdir(parents=True)
    yaml_dir.mkdir(parents=True, exist_ok=True)
    view_results: dict[str, dict[str, object]] = {}
    for view in ("A", "B"):
        view_results[view] = materialize_view(
            view=view,
            units=units,
            repeats=repeats_by_view[view],
            output=output_root / view,
            report=report_root / view,
            yaml_path=yaml_paths[view],
            v7=v7,
        )

    val_after = fixed_val_snapshot(v7)
    train_inventory_after = fast_inventory(
        (v7 / "images" / "train", v7 / "labels" / "train")
    )
    val_unchanged = val_before == val_after
    train_unchanged = train_inventory_before == train_inventory_after
    common_checks = {
        "fixed_val_exact_before": bool(val_before["exact_match"]),
        "fixed_val_exact_after": bool(val_after["exact_match"]),
        "fixed_val_unchanged_during_build": val_unchanged,
        "v7_train_inventory_unchanged_during_build": train_unchanged,
        "old_figshare_images_excluded": (
            v7_audit["old_figshare_images_excluded"]
            == EXPECTED_OLD_FIGSHARE_IMAGES
        ),
        "old_figshare_units_materialized_zero": all(
            not unit.image.name.lower().startswith(FIGSHARE_PREFIX)
            for unit in nonfig_units
        ),
        "safe_figshare_representatives_exactly_99": len(figshare_units) == 99,
        "publisher_val_materialized_zero": all(
            unit.publisher_split == "train" for unit in figshare_units
        ),
        "drowning_mapped_to_passive_zero": all(
            unit.publisher_source_class in SAFE_SOURCE_MAP for unit in figshare_units
        ),
        "manual_units_class_1_only": all(
            all(class_id == 1 for class_id, _ in unit.rows)
            for unit in manual_units
        ),
        "manual_units_nonempty": all(unit.rows for unit in manual_units),
        "manual_sha_duplicates_zero": all(
            package["image_sha_duplicates"] == 0 for package in manual_audit
        ),
        "training_not_started_by_builder": True,
    }

    all_gates_pass = True
    for view in ("A", "B"):
        result = view_results[view]
        view_checks = {
            **common_checks,
            **result["checks"],
            "effective_sample_count_exact": (
                result["effective_samples"] == expected_samples[view]
            ),
        }
        gate_pass = all(view_checks.values())
        all_gates_pass = all_gates_pass and gate_pass
        gate = {
            "status": "DATA_BUILD_GATE_PASSED_TRAINING_NOT_RUN"
            if gate_pass
            else "DATA_BUILD_GATE_FAILED",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "view": view,
            "gate_pass": gate_pass,
            "checks": view_checks,
            "fixed_val": val_after,
            "class_counts": {
                "physical": result["physical_class_instances"],
                "effective": result["effective_class_instances"],
            },
        }
        gate_path = report_root / view / "gate_report.json"
        gate_path.write_text(
            json.dumps(gate, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result["gate_report"] = gate_path.as_posix()
        result["gate_pass"] = gate_pass
        result.pop("checks")
        (report_root / view / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    combined = {
        "status": "A_B_DATA_BUILD_GATE_PASSED_TRAINING_NOT_RUN"
        if all_gates_pass
        else "A_B_DATA_BUILD_GATE_FAILED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_v7": v7.as_posix(),
        "policy": {
            "A": (
                "legacy_base=2x; Wang=1x; v7_frozen=4x; "
                "safe_Figshare=1x; manual=1x"
            ),
            "B": (
                "legacy_base_nonpassive=2x; legacy_base_passive=3x; "
                "Wang=1x; v7_frozen=4x; safe_Figshare=1x; manual=1x"
            ),
            "legacy_passive_images": EXPECTED_LEGACY_PASSIVE_IMAGES,
            "safe_mapping": {
                "Swimming(0)": "swimming(2)",
                "Struggling(1)": "active_drowning(0)",
                "Drowning(2)": "quarantine",
            },
        },
        "v7_audit": v7_audit,
        "figshare_audit": figshare_audit,
        "manual_packages": manual_audit,
        "physical_source_group_images": dict(sorted(physical_group_counts.items())),
        "preexisting_nonmanual_duplicate_hash_groups": len(
            preexisting_duplicate_hashes
        ),
        "manual_duplicate_policy": (
            "hard failure within/between manual packages and against all admitted "
            "nonmanual candidates"
        ),
        "fixed_val_before": val_before,
        "fixed_val_after": val_after,
        "fixed_val_unchanged": val_unchanged,
        "v7_train_inventory_unchanged": train_unchanged,
        "views": view_results,
        "all_gates_pass": all_gates_pass,
        "training_started": False,
    }
    (report_root / "summary.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (report_root / "gate_report.json").write_text(
        json.dumps(
            {
                "status": combined["status"],
                "all_gates_pass": all_gates_pass,
                "view_gate_pass": {
                    view: view_results[view]["gate_pass"] for view in ("A", "B")
                },
                "training_started": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not all_gates_pass:
        raise RuntimeError(f"A/B data gate failed; inspect {report_root}")
    print(json.dumps(combined, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
