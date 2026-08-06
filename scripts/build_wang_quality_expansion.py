#!/usr/bin/env python3
"""Build a quality-filtered, same-domain-balanced Wang training expansion.

The frozen validation and test splits are copied from Drowning 2K Curated v1.
Wang source classes 0/1 (swimming/tread water) map to swimming, while source
class 2 maps to active drowning according to the source paper's simulated
drowning definition. Candidate filtering and every selected file are audited.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = {0: "swimming", 1: "tread_water", 2: "drowning"}
TARGET_IDS = {0: 2, 1: 2, 2: 0}
TARGET_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical", type=Path, default=ROOT / "datasets" / "drowning_2k_curated"
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "datasets" / "_sources" / "wang_kaikai_balanced_660" / "source_manifest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "drowning_2k_plus_wang_quality_v1",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=ROOT / "data" / "drowning_2k_plus_wang_quality_v1.yaml",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=ROOT / "reports" / "wang_balanced_quality_selection.csv",
    )
    parser.add_argument(
        "--source-targets",
        type=int,
        nargs=3,
        metavar=("SWIMMING", "TREAD_WATER", "DROWNING"),
        default=(80, 80, 160),
        help="Selected counts for Wang source classes 0, 1, and 2.",
    )
    parser.add_argument("--near-threshold", type=int, default=3)
    parser.add_argument(
        "--target-near-threshold",
        type=int,
        default=6,
        help="Crop dHash threshold; a source pair is duplicate only when full-frame and target-crop hashes agree.",
    )
    parser.add_argument("--cross-dataset-threshold", type=int, default=3)
    parser.add_argument("--mode", choices=("copy", "hardlink"), default="hardlink")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, :-1] > resized[:, 1:]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def audit_compatible_dhash(path: Path) -> int:
    """Match the PIL/Lanczos dHash used by scripts/audit_dataset.py."""
    with Image.open(path) as image:
        grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            value = (value << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return value


def read_labels(path: Path, expected_source_class: int) -> tuple[list[list[float]], list[str]]:
    boxes: list[list[float]] = []
    errors: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line_{line_number}_field_count")
            continue
        try:
            class_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"line_{line_number}_non_numeric")
            continue
        if class_id != expected_source_class:
            errors.append(f"line_{line_number}_unexpected_class_{class_id}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"line_{line_number}_invalid_box")
        if x - w / 2 < -1e-6 or y - h / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y + h / 2 > 1 + 1e-6:
            errors.append(f"line_{line_number}_outside_box")
        boxes.append([x, y, w, h])
    if not boxes:
        errors.append("empty_label")
    return boxes, errors


def image_record(row: dict[str, str]) -> dict[str, object]:
    image_path = Path(row["local_image"])
    label_path = Path(row["local_label"])
    source_class = int(row["source_class_id"])
    image = cv2.imread(str(image_path))
    if image is None:
        return {**row, "hard_errors": "unreadable_image", "selected": False}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes, label_errors = read_labels(label_path, source_class)
    areas = [box[2] * box[3] for box in boxes]
    centers = [(box[0], box[1]) for box in boxes]
    mean_x = float(np.mean([point[0] for point in centers])) if centers else 0.5
    mean_y = float(np.mean([point[1] for point in centers])) if centers else 0.5
    largest_area = max(areas, default=0.0)
    target_crop = image
    if boxes:
        x, y, w, h = boxes[max(range(len(boxes)), key=lambda index: areas[index])]
        pad_x, pad_y = w * 0.20, h * 0.20
        left = max(0, int((x - w / 2 - pad_x) * image.shape[1]))
        top = max(0, int((y - h / 2 - pad_y) * image.shape[0]))
        right = min(image.shape[1], int((x + w / 2 + pad_x) * image.shape[1]))
        bottom = min(image.shape[0], int((y + h / 2 + pad_y) * image.shape[0]))
        if right > left and bottom > top:
            target_crop = image[top:bottom, left:right]
    if largest_area < 0.005:
        scale_bin = "tiny"
    elif largest_area < 0.02:
        scale_bin = "small"
    elif largest_area < 0.08:
        scale_bin = "medium"
    else:
        scale_bin = "large"
    frame_number = int(image_path.stem)
    full_hash = dhash(image)
    target_hash = dhash(target_crop)
    audit_hash = audit_compatible_dhash(image_path)
    return {
        **row,
        "frame_number": frame_number,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "sha256": sha256_file(image_path),
        "dhash_int": full_hash,
        "dhash": f"{full_hash:016x}",
        "target_dhash_int": target_hash,
        "target_dhash": f"{target_hash:016x}",
        "audit_dhash_int": audit_hash,
        "audit_dhash": f"{audit_hash:016x}",
        "brightness": round(float(gray.mean()), 4),
        "contrast": round(float(gray.std()), 4),
        "laplacian_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 4),
        "box_count": len(boxes),
        "min_box_area": round(min(areas, default=0.0), 8),
        "max_box_area": round(largest_area, 8),
        "scale_bin": scale_bin,
        "camera_cell": f"{min(int(mean_x * 3), 2)}_{min(int(mean_y * 3), 2)}",
        "temporal_block": frame_number // 250,
        "label_boxes": boxes,
        "hard_errors": ";".join(label_errors),
        "selected": False,
        "selection_reason": "",
    }


def canonical_hashes(dataset: Path) -> tuple[set[str], list[int]]:
    exact: set[str] = set()
    perceptual: list[int] = []
    for split in ("train", "val", "test"):
        for image_path in (dataset / "images" / split).iterdir():
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            exact.add(sha256_file(image_path))
            perceptual.append(audit_compatible_dhash(image_path))
    return exact, perceptual


def quality_score(row: dict[str, object]) -> float:
    sharpness = math.log1p(float(row["laplacian_var"]))
    contrast = min(float(row["contrast"]), 80.0) / 20.0
    exposure_penalty = abs(float(row["brightness"]) - 128.0) / 128.0
    return sharpness + contrast - exposure_penalty


def round_robin_coverage(
    rows: list[dict[str, object]], target: int, near_threshold: int, target_near_threshold: int
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (str(row["scale_bin"]), str(row["camera_cell"]), int(row["temporal_block"]))
        groups[key].append(row)
    for members in groups.values():
        members.sort(key=lambda row: (-quality_score(row), int(row["frame_number"])))
    selected: list[dict[str, object]] = []
    selected_hashes: list[tuple[int, int]] = []
    ordered_keys = sorted(groups)
    while len(selected) < target and ordered_keys:
        next_keys = []
        for key in ordered_keys:
            bucket = groups[key]
            chosen = None
            while bucket:
                candidate = bucket.pop(0)
                value = int(candidate["dhash_int"])
                target_value = int(candidate["target_dhash_int"])
                if any(
                    (value ^ existing).bit_count() <= near_threshold
                    and (target_value ^ existing_target).bit_count() <= target_near_threshold
                    for existing, existing_target in selected_hashes
                ):
                    candidate["selection_reason"] = "within_class_near_duplicate"
                    continue
                chosen = candidate
                break
            if bucket:
                next_keys.append(key)
            if chosen is not None:
                chosen["selected"] = True
                chosen["selection_reason"] = "quality_coverage_selected"
                selected.append(chosen)
                selected_hashes.append((int(chosen["dhash_int"]), int(chosen["target_dhash_int"])))
                if len(selected) == target:
                    break
        ordered_keys = next_keys
    return selected


def transfer(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        os.link(source, destination)


def copy_canonical(canonical: Path, temporary: Path, mode: str) -> list[dict[str, str]]:
    manifest_path = canonical / "curation_manifest.csv"
    existing_manifest: dict[str, dict[str, str]] = {}
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            existing_manifest = {row["image"]: row for row in csv.DictReader(handle)}
    output_rows: list[dict[str, str]] = []
    for split in ("train", "val", "test"):
        for image_path in sorted((canonical / "images" / split).iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = canonical / "labels" / split / f"{image_path.stem}.txt"
            destination_image = temporary / "images" / split / image_path.name
            destination_label = temporary / "labels" / split / label_path.name
            transfer(image_path, destination_image, mode)
            transfer(label_path, destination_label, mode)
            relative = f"images/{split}/{image_path.name}"
            previous = existing_manifest.get(relative, {})
            output_rows.append(
                {
                    "split": split,
                    "origin": previous.get("origin", "drowning_2k_curated_v1"),
                    "source_class": previous.get("assigned_class", ""),
                    "target_class": previous.get("assigned_class", ""),
                    "source_group": previous.get("source_group", ""),
                    "selection_reason": previous.get("selection_tier", "canonical_v1"),
                    "original_image": previous.get("original_image", ""),
                    "image": relative,
                    "label": f"labels/{split}/{label_path.name}",
                    "license": previous.get("license", ""),
                    "source_url": previous.get("source_url", ""),
                    "paper_doi": "",
                }
            )
    return output_rows


def main() -> None:
    args = parse_args()
    canonical = args.canonical.resolve()
    output = args.output.resolve()
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Output or temporary path already exists: {output}")
    with args.source_manifest.resolve().open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    records = [image_record(row) for row in source_rows]
    canonical_exact, canonical_dhashes = canonical_hashes(canonical)

    exact_seen: set[str] = set()
    eligible: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in records:
        errors = [part for part in str(row.get("hard_errors", "")).split(";") if part]
        if row.get("sha256") in canonical_exact:
            errors.append("exact_duplicate_of_canonical")
        if row.get("sha256") in exact_seen:
            errors.append("exact_duplicate_within_source")
        if row.get("sha256"):
            exact_seen.add(str(row["sha256"]))
        value = int(row.get("audit_dhash_int", 0))
        cross_distance = min(((value ^ existing).bit_count() for existing in canonical_dhashes), default=64)
        row["min_dhash_to_canonical"] = cross_distance
        if cross_distance <= args.cross_dataset_threshold:
            errors.append("near_duplicate_of_canonical")
        if float(row.get("laplacian_var", 0)) < 20:
            errors.append("severe_blur")
        if float(row.get("contrast", 0)) < 15:
            errors.append("severe_low_contrast")
        if not 20 <= float(row.get("brightness", 0)) <= 235:
            errors.append("severe_exposure")
        if float(row.get("min_box_area", 0)) < 0.0001:
            errors.append("extremely_tiny_box")
        row["hard_errors"] = ";".join(sorted(set(errors)))
        if errors:
            row["selection_reason"] = "excluded_quality_or_duplicate"
        else:
            eligible[int(row["source_class_id"])].append(row)

    selected: list[dict[str, object]] = []
    target_by_source = dict(zip(SOURCE_NAMES, args.source_targets))
    for source_class in SOURCE_NAMES:
        chosen = round_robin_coverage(
            eligible[source_class],
            target_by_source[source_class],
            args.near_threshold,
            args.target_near_threshold,
        )
        if len(chosen) < target_by_source[source_class]:
            raise ValueError(
                f"Only {len(chosen)} quality/diversity candidates for {SOURCE_NAMES[source_class]}; "
                f"target is {target_by_source[source_class]}"
            )
        selected.extend(chosen)

    manifest_rows: list[dict[str, str]] = []
    try:
        manifest_rows.extend(copy_canonical(canonical, temporary, args.mode))
        for row in sorted(selected, key=lambda item: (int(item["source_class_id"]), int(item["frame_number"]))):
            source_class = int(row["source_class_id"])
            target_id = TARGET_IDS[source_class]
            source_image = Path(str(row["local_image"]))
            source_label = Path(str(row["local_label"]))
            destination_name = f"wang_{source_class}_{source_image.name}"
            destination_image = temporary / "images" / "train" / destination_name
            destination_label = temporary / "labels" / "train" / f"{Path(destination_name).stem}.txt"
            transfer(source_image, destination_image, args.mode)
            remapped = []
            for line in source_label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                parts[0] = str(target_id)
                remapped.append(" ".join(parts))
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            destination_label.write_text("\n".join(remapped) + "\n", encoding="utf-8")
            manifest_rows.append(
                {
                    "split": "train",
                    "origin": "wang_kaikai_drowning_detection_dataset",
                    "source_class": SOURCE_NAMES[source_class],
                    "target_class": TARGET_NAMES[target_id],
                    "source_group": f"wang_indoor_drone_class_{source_class}_block_{row['temporal_block']}",
                    "selection_reason": str(row["selection_reason"]),
                    "original_image": str(row["source_image"]),
                    "image": f"images/train/{destination_name}",
                    "label": f"labels/train/{destination_label.name}",
                    "license": str(row["license"]),
                    "source_url": str(row["source_url"]),
                    "paper_doi": str(row["paper_doi"]),
                }
            )

        with (temporary / "curation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
            writer.writeheader()
            writer.writerows(manifest_rows)

        split_counts = Counter(row["split"] for row in manifest_rows)
        source_counts = Counter(SOURCE_NAMES[int(row["source_class_id"])] for row in selected)
        target_counts = Counter(TARGET_NAMES[TARGET_IDS[int(row["source_class_id"])]] for row in selected)
        summary = {
            "base_dataset": str(canonical),
            "source_manifest": str(args.source_manifest.resolve()),
            "image_counts": dict(split_counts),
            "external_selected": len(selected),
            "external_source_class_counts": dict(source_counts),
            "external_target_class_counts": dict(target_counts),
            "candidate_exclusion_reasons": dict(
                Counter(
                    reason
                    for row in records
                    for reason in str(row["hard_errors"]).split(";")
                    if reason
                )
            ),
            "near_duplicate_threshold": args.near_threshold,
            "target_crop_near_duplicate_threshold": args.target_near_threshold,
            "cross_dataset_near_threshold": args.cross_dataset_threshold,
            "selection_method": "quality filtering plus round-robin coverage over scale, camera cell, and temporal block",
            "frozen_validation_and_test": True,
            "wang_mapping": {
                "swimming": "swimming",
                "tread_water": "swimming",
                "drowning": "active_drowning",
            },
            "license_caveat": "Source paper makes data public, but the GitHub repository has no explicit license file.",
        }
        (temporary / "dataset_info.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.rename(output)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    args.audit_csv.resolve().parent.mkdir(parents=True, exist_ok=True)
    export_fields = [
        key for key in records[0]
        if key not in {"dhash_int", "target_dhash_int", "audit_dhash_int", "label_boxes"}
    ]
    with args.audit_csv.resolve().open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=export_fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in export_fields} for row in records)
    args.data_yaml.resolve().write_text(
        "# Drowning 2K Curated v1 plus quality-filtered same-domain-balanced Wang training data\n"
        f"path: {output.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        "nc: 3\nnames:\n  0: active_drowning\n  1: passive_drowning\n  2: swimming\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
