"""Build an isolated, auditable Figshare semantic-clean training view.

This builder never edits the v7 dataset.  It removes every legacy
``figshare_v2_*`` training item from the candidate view, then admits only
publisher-train representatives whose source semantics can be mapped safely:

* Swimming (source 0) -> swimming (project 2)
* Struggling (source 1) -> active_drowning (project 0)
* Drowning (source 2) -> quarantine (no automatic passive mapping)

Non-Figshare v7 images that contain passive_drowning are materialized at 3x by
default.  Every replay occurrence has a distinct filesystem path so YOLOv5's
label cache cannot collapse repeated text-index entries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
SOURCE_NAMES = {0: "Swimming", 1: "Struggling", 2: "Drowning"}
SAFE_SOURCE_MAP = {0: 2, 1: 0}
FIGSHARE_PREFIX = "figshare_v2_"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def files_under(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def manifest_digest(root: Path) -> tuple[str, int]:
    """Match the manifest hash algorithm used by the v7 builder."""

    digest = hashlib.sha256()
    files = files_under(root)
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper(), len(files)


def inventory_digest(roots: Iterable[Path]) -> tuple[str, int]:
    """Fast read-only inventory used to prove that v7 train was not changed."""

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


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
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
            raise RuntimeError(f"Out-of-range YOLO box at {path}:{line_number}")
        rows.append((class_id, parts[1:]))
    if not rows:
        raise RuntimeError(f"Empty label is not allowed in this view: {path}")
    return rows


def rows_to_text(rows: list[tuple[int, list[str]]]) -> str:
    return "".join(f"{class_id} {' '.join(values)}\n" for class_id, values in rows)


def safe_token(text: str, limit: int = 68) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return (token or "item")[:limit]


def materialize_image(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy2"


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_frozen_groups(project_root: Path) -> dict[str, str]:
    manifest = (
        project_root
        / "reports"
        / "data_expansion_v7_review"
        / "v7_trainable_candidates_frozen_v1"
        / "frozen_manifest.csv"
    )
    if not manifest.is_file():
        return {}
    mapping: dict[str, str] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = Path(row["frozen_image"]).name
            group = row.get("production_group", "unknown") or "unknown"
            mapping[name] = f"v7_frozen/{group}"
    return mapping


def nonfig_source_group(image_name: str, frozen_groups: dict[str, str]) -> str:
    if image_name in frozen_groups:
        return frozen_groups[image_name]
    if image_name.startswith("wang2628_"):
        return "wang_kaikai"
    return "legacy_base"


def resolve_source_image(figshare_root: Path, relative: str) -> Path:
    path = (figshare_root / Path(relative)).resolve()
    if not path.is_file():
        raise RuntimeError(f"Missing Figshare source image: {path}")
    if figshare_root not in path.parents:
        raise RuntimeError(f"Figshare path escaped source root: {path}")
    return path


def load_representatives(path: Path) -> tuple[list[dict[str, object]], dict[str, dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("representative_manifest.json must be an object by class id")
    rows: list[dict[str, object]] = []
    by_image: dict[str, dict] = {}
    for key, values in sorted(payload.items(), key=lambda item: int(item[0])):
        class_id = int(key)
        if class_id not in SOURCE_NAMES or not isinstance(values, list):
            raise RuntimeError(f"Invalid representative class entry: {key!r}")
        for raw in values:
            row = dict(raw)
            if int(row["class_id"]) != class_id:
                raise RuntimeError(f"Representative class mismatch: {row}")
            image = Path(str(row["image"])).as_posix()
            if image in by_image:
                raise RuntimeError(f"Duplicate representative image: {image}")
            if row.get("split") not in {"train", "val"}:
                raise RuntimeError(f"Unexpected representative split: {row}")
            row["image"] = image
            row["label"] = Path(str(row["label"])).as_posix()
            rows.append(row)
            by_image[image] = row
    return rows, by_image


def evaluation_snapshot(v7: Path, v7_summary: dict) -> dict[str, dict[str, object]]:
    snapshot: dict[str, dict[str, object]] = {}
    expected_splits = v7_summary.get("evaluation_splits", {})
    for split in ("val", "test", "external_val"):
        if split not in expected_splits:
            raise RuntimeError(f"v7 summary has no locked split: {split}")
        image_hash, image_count = manifest_digest(v7 / "images" / split)
        label_hash, label_count = manifest_digest(v7 / "labels" / split)
        expected = expected_splits[split]
        snapshot[split] = {
            "images": image_count,
            "labels": label_count,
            "image_manifest_sha256": image_hash,
            "label_manifest_sha256": label_hash,
            "expected_images": int(expected["images"]),
            "expected_labels": int(expected["labels"]),
            "expected_image_manifest_sha256": expected["image_manifest_sha256"],
            "expected_label_manifest_sha256": expected["label_manifest_sha256"],
            "matches_v7_summary": (
                image_count == int(expected["images"])
                and label_count == int(expected["labels"])
                and image_hash == expected["image_manifest_sha256"]
                and label_hash == expected["label_manifest_sha256"]
            ),
        }
    return snapshot


def class_counts_named(counter: Counter[int]) -> dict[str, int]:
    return {PROJECT_NAMES[class_id]: int(counter[class_id]) for class_id in PROJECT_NAMES}


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build the isolated v8 Figshare semantic-clean training view."
    )
    parser.add_argument(
        "--source-v7",
        type=Path,
        default=project_root / "datasets" / "drowning_10k_multisource_v7",
    )
    parser.add_argument(
        "--v7-summary",
        type=Path,
        default=project_root / "reports" / "drowning_v7_training_view" / "summary.json",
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
    )
    parser.add_argument(
        "--figshare-audit-summary",
        type=Path,
        default=(
            project_root
            / "reports"
            / "data_expansion_v7_review"
            / "figshare_underwater_v2"
            / "audit_summary.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            project_root
            / "datasets"
            / "_generated"
            / "drowning_v8_figshare_semantic_clean_view"
        ),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=project_root / "reports" / "drowning_v8_figshare_semantic_clean_view",
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=(
            project_root
            / "data"
            / "drowning_10k_multisource_v8_figshare_semantic_clean.yaml"
        ),
    )
    parser.add_argument("--passive-repeats", type=int, default=3)
    parser.add_argument("--other-repeats", type=int, default=1)
    args = parser.parse_args()

    v7 = args.source_v7.resolve()
    v7_summary_path = args.v7_summary.resolve()
    figshare_root = args.figshare_root.resolve()
    representatives_path = args.representative_manifest.resolve()
    audit_summary_path = args.figshare_audit_summary.resolve()
    output = args.output_root.resolve()
    report = args.report_dir.resolve()
    yaml_path = args.yaml.resolve()

    if args.passive_repeats < 1 or args.other_repeats < 1:
        raise RuntimeError("Replay counts must both be positive integers")
    for required in (
        v7,
        v7_summary_path,
        figshare_root,
        representatives_path,
        audit_summary_path,
    ):
        if not required.exists():
            raise RuntimeError(f"Required input does not exist: {required}")
    for target in (output, report, yaml_path):
        if target.exists():
            raise RuntimeError(f"Refusing to overwrite existing output: {target}")

    v7_summary = json.loads(v7_summary_path.read_text(encoding="utf-8"))
    audit_summary = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    representative_rows, representative_by_image = load_representatives(
        representatives_path
    )

    eval_before = evaluation_snapshot(v7, v7_summary)
    if not all(row["matches_v7_summary"] for row in eval_before.values()):
        raise RuntimeError("Locked v7 evaluation hashes do not match the v7 summary")
    v7_train_inventory_before = inventory_digest(
        (v7 / "images" / "train", v7 / "labels" / "train")
    )

    v7_images = image_files(v7 / "images" / "train")
    figshare_v7_images = [
        image for image in v7_images if image.name.lower().startswith(FIGSHARE_PREFIX)
    ]
    nonfig_images = [image for image in v7_images if image not in figshare_v7_images]
    expected_figshare_train = int(audit_summary["split_counts"]["train"])
    if len(figshare_v7_images) != expected_figshare_train:
        raise RuntimeError(
            f"Expected {expected_figshare_train} v7 Figshare train images, "
            f"found {len(figshare_v7_images)}"
        )

    old_figshare_instances: Counter[int] = Counter()
    for image in figshare_v7_images:
        label = v7 / "labels" / "train" / f"{image.stem}.txt"
        old_figshare_instances.update(class_id for class_id, _ in parse_label(label))

    # Audit all publisher files, not merely the selected representatives.  This
    # makes the exclusion/quarantine claim independently countable.
    figshare_decisions: list[dict[str, object]] = []
    quarantine_rows: list[dict[str, object]] = []
    accepted_representatives: list[dict[str, object]] = []
    source_split_counts: Counter[str] = Counter()
    source_class_counts: Counter[int] = Counter()
    accepted_keys: set[str] = set()
    publisher_val_added = 0

    for split in ("train", "val"):
        source_images = {
            image.stem: image for image in image_files(figshare_root / "images" / split)
        }
        all_source_labels = sorted((figshare_root / "labels" / split).glob("*.txt"))
        metadata_labels = [
            label for label in all_source_labels if label.stem not in source_images
        ]
        if {label.name.lower() for label in metadata_labels} - {"classes.txt"}:
            raise RuntimeError(
                f"Unexpected labels without images in {split}: {metadata_labels}"
            )
        source_labels = [
            label for label in all_source_labels if label.stem in source_images
        ]
        if len(source_images) != len(source_labels):
            raise RuntimeError(f"Figshare image/label mismatch in {split}")
        for label in source_labels:
            image = source_images.get(label.stem)
            if image is None:
                raise RuntimeError(f"Missing source image for {label}")
            label_rows = parse_label(label)
            source_classes = {class_id for class_id, _ in label_rows}
            if len(source_classes) != 1:
                raise RuntimeError(f"Mixed source classes are not supported: {label}")
            source_class = next(iter(source_classes))
            source_split_counts[split] += 1
            source_class_counts[source_class] += 1
            relative_image = image.relative_to(figshare_root).as_posix()
            relative_label = label.relative_to(figshare_root).as_posix()
            representative = representative_by_image.get(relative_image)
            is_representative = representative is not None

            if source_class == 2:
                decision = "quarantine_semantics_unresolved"
                target_class: int | str = ""
            elif split != "train":
                decision = "exclude_publisher_val"
                target_class = ""
            elif not is_representative:
                decision = "exclude_not_representative"
                target_class = ""
            else:
                decision = "include_semantic_clean_representative"
                target_class = SAFE_SOURCE_MAP[source_class]
                accepted_keys.add(relative_image)
                accepted_representatives.append(representative)
                if split == "val":
                    publisher_val_added += 1

            decision_row = {
                "publisher_split": split,
                "source_class_id": source_class,
                "source_class_name": SOURCE_NAMES[source_class],
                "image": relative_image,
                "label": relative_label,
                "is_representative": is_representative,
                "decision": decision,
                "target_class_id": target_class,
                "target_class_name": (
                    PROJECT_NAMES[int(target_class)] if target_class != "" else ""
                ),
            }
            figshare_decisions.append(decision_row)
            if source_class == 2:
                quarantine_rows.append(
                    {
                        **decision_row,
                        "quarantine_reason": (
                            "Source label Drowning is visually active/ambiguous and is not "
                            "accepted as project passive_drowning without verified semantics."
                        ),
                    }
                )

    if len(figshare_decisions) != int(audit_summary["images"]):
        raise RuntimeError("Full Figshare decision manifest does not cover every source image")
    expected_source_classes = {
        int(key): int(value) for key, value in audit_summary["class_counts"].items()
    }
    if dict(source_class_counts) != expected_source_classes:
        raise RuntimeError(
            f"Figshare class counts differ from audit: {dict(source_class_counts)}"
        )
    if dict(source_split_counts) != {
        key: int(value) for key, value in audit_summary["split_counts"].items()
    }:
        raise RuntimeError("Figshare split counts differ from audit")

    expected_accepted = {
        str(row["image"])
        for row in representative_rows
        if row["split"] == "train" and int(row["class_id"]) in SAFE_SOURCE_MAP
    }
    if accepted_keys != expected_accepted:
        raise RuntimeError("Accepted representatives do not exactly match the safe policy")
    if publisher_val_added:
        raise RuntimeError("Publisher val leakage detected")

    frozen_groups = load_frozen_groups(project_root)
    output_images = output / "images" / "train"
    output_labels = output / "labels" / "train"
    output_images.mkdir(parents=True)
    output_labels.mkdir(parents=True)
    report.mkdir(parents=True)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    physical_counter: Counter[int] = Counter()
    effective_counter: Counter[int] = Counter()
    physical_presence: Counter[int] = Counter()
    effective_presence: Counter[int] = Counter()
    physical_source_groups: Counter[str] = Counter()
    effective_source_groups: Counter[str] = Counter()
    materialization_methods: Counter[str] = Counter()
    replay_policy_counts: Counter[str] = Counter()
    candidate_rows: list[dict[str, object]] = []
    provenance_rows: list[dict[str, object]] = []
    train_index: list[str] = []
    destination_names: set[str] = set()
    passive_containing_nonfig = 0

    def add_unit(
        *,
        unit_index: int,
        source_image: Path,
        source_label: Path,
        label_rows: list[tuple[int, list[str]]],
        source_group: str,
        origin_kind: str,
        repeats: int,
        publisher_split: str = "",
        publisher_class_id: int | str = "",
        representative_frame_id: int | str = "",
        expected_image_sha256: str = "",
    ) -> None:
        nonlocal passive_containing_nonfig
        classes = [class_id for class_id, _ in label_rows]
        class_set = sorted(set(classes))
        if origin_kind == "v7_non_figshare" and 1 in class_set:
            passive_containing_nonfig += 1
        physical_counter.update(classes)
        physical_presence.update(class_set)
        physical_source_groups[source_group] += 1
        replay_policy_counts[f"{repeats}x"] += 1
        source_image_sha = sha256(source_image)
        if expected_image_sha256 and source_image_sha.lower() != expected_image_sha256.lower():
            raise RuntimeError(f"Representative SHA-256 mismatch: {source_image}")
        label_text = rows_to_text(label_rows)
        source_label_sha = sha256(source_label)
        physical_unit_id = f"u{unit_index:05d}"
        candidate_rows.append(
            {
                "physical_unit_id": physical_unit_id,
                "origin_kind": origin_kind,
                "source_group": source_group,
                "source_image": source_image.as_posix(),
                "source_label": source_label.as_posix(),
                "source_image_sha256": source_image_sha,
                "source_label_sha256": source_label_sha,
                "project_class_ids": ";".join(map(str, class_set)),
                "project_class_names": ";".join(PROJECT_NAMES[x] for x in class_set),
                "instances": len(classes),
                "repeats": repeats,
                "publisher_split": publisher_split,
                "publisher_class_id": publisher_class_id,
                "representative_frame_id": representative_frame_id,
            }
        )
        token = safe_token(source_image.stem)
        path_key = hashlib.sha256(source_image.as_posix().encode("utf-8")).hexdigest()[:10]
        group_token = safe_token(source_group, limit=34)
        for repeat_index in range(repeats):
            destination_stem = (
                f"{physical_unit_id}_{group_token}_{token}_{path_key}__r{repeat_index:02d}"
            )
            destination_image = output_images / f"{destination_stem}{source_image.suffix.lower()}"
            destination_label = output_labels / f"{destination_stem}.txt"
            if destination_image.name in destination_names:
                raise RuntimeError(f"Destination collision: {destination_image.name}")
            destination_names.add(destination_image.name)
            image_method = materialize_image(source_image, destination_image)
            materialization_methods[f"image_{image_method}"] += 1
            destination_label.write_text(label_text, encoding="utf-8")
            materialization_methods["label_rewrite"] += 1
            effective_counter.update(classes)
            effective_presence.update(class_set)
            effective_source_groups[source_group] += 1
            train_index.append(destination_image.resolve().as_posix())
            provenance_rows.append(
                {
                    "effective_sample_index": len(provenance_rows),
                    "physical_unit_id": physical_unit_id,
                    "repeat_index": repeat_index,
                    "origin_kind": origin_kind,
                    "source_group": source_group,
                    "source_image": source_image.as_posix(),
                    "source_label": source_label.as_posix(),
                    "source_image_sha256": source_image_sha,
                    "source_label_sha256": source_label_sha,
                    "materialized_image": destination_image.resolve().as_posix(),
                    "materialized_label": destination_label.resolve().as_posix(),
                    "materialized_label_sha256": sha256_text(label_text),
                    "image_materialization": image_method,
                    "label_materialization": "semantic_rewrite",
                    "project_class_ids": ";".join(map(str, class_set)),
                    "project_class_names": ";".join(PROJECT_NAMES[x] for x in class_set),
                    "instances": len(classes),
                    "publisher_split": publisher_split,
                    "publisher_class_id": publisher_class_id,
                    "representative_frame_id": representative_frame_id,
                }
            )

    unit_index = 0
    for image in nonfig_images:
        label = v7 / "labels" / "train" / f"{image.stem}.txt"
        if not label.is_file():
            raise RuntimeError(f"Missing v7 label: {label}")
        label_rows = parse_label(label)
        repeats = args.passive_repeats if any(row[0] == 1 for row in label_rows) else args.other_repeats
        add_unit(
            unit_index=unit_index,
            source_image=image,
            source_label=label,
            label_rows=label_rows,
            source_group=nonfig_source_group(image.name, frozen_groups),
            origin_kind="v7_non_figshare",
            repeats=repeats,
        )
        unit_index += 1

    for representative in sorted(
        accepted_representatives,
        key=lambda row: (int(row["class_id"]), int(row["frame_id"])),
    ):
        source_class = int(representative["class_id"])
        source_image = resolve_source_image(figshare_root, str(representative["image"]))
        source_label = (figshare_root / Path(str(representative["label"]))).resolve()
        if not source_label.is_file() or figshare_root not in source_label.parents:
            raise RuntimeError(f"Invalid Figshare representative label: {source_label}")
        raw_rows = parse_label(source_label)
        if any(class_id != source_class for class_id, _ in raw_rows):
            raise RuntimeError(f"Representative source class mismatch: {source_label}")
        mapped_rows = [(SAFE_SOURCE_MAP[class_id], values) for class_id, values in raw_rows]
        add_unit(
            unit_index=unit_index,
            source_image=source_image,
            source_label=source_label,
            label_rows=mapped_rows,
            source_group="figshare_semantic_clean_representatives",
            origin_kind="figshare_representative",
            repeats=args.other_repeats,
            publisher_split=str(representative["split"]),
            publisher_class_id=source_class,
            representative_frame_id=int(representative["frame_id"]),
            expected_image_sha256=str(representative["sha256"]),
        )
        unit_index += 1

    index_path = report / "train_materialized_v8.txt"
    index_text = "".join(f"{path}\n" for path in train_index)
    index_path.write_text(index_text, encoding="utf-8")

    candidate_fields = [
        "physical_unit_id",
        "origin_kind",
        "source_group",
        "source_image",
        "source_label",
        "source_image_sha256",
        "source_label_sha256",
        "project_class_ids",
        "project_class_names",
        "instances",
        "repeats",
        "publisher_split",
        "publisher_class_id",
        "representative_frame_id",
    ]
    write_csv(report / "candidate_index.csv", candidate_rows, candidate_fields)
    provenance_fields = [
        "effective_sample_index",
        "physical_unit_id",
        "repeat_index",
        "origin_kind",
        "source_group",
        "source_image",
        "source_label",
        "source_image_sha256",
        "source_label_sha256",
        "materialized_image",
        "materialized_label",
        "materialized_label_sha256",
        "image_materialization",
        "label_materialization",
        "project_class_ids",
        "project_class_names",
        "instances",
        "publisher_split",
        "publisher_class_id",
        "representative_frame_id",
    ]
    write_csv(report / "provenance.csv", provenance_rows, provenance_fields)
    decision_fields = [
        "publisher_split",
        "source_class_id",
        "source_class_name",
        "image",
        "label",
        "is_representative",
        "decision",
        "target_class_id",
        "target_class_name",
    ]
    write_csv(
        report / "figshare_decision_manifest.csv", figshare_decisions, decision_fields
    )
    write_csv(
        report / "quarantine_manifest.csv",
        quarantine_rows,
        decision_fields + ["quarantine_reason"],
    )

    yaml_text = "\n".join(
        [
            f"path: {v7.as_posix()}",
            f"train: {index_path.as_posix()}",
            "val: images/val",
            "nc: 3",
            "names: [active_drowning, passive_drowning, swimming]",
            "",
        ]
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    materialized_images = image_files(output_images)
    materialized_labels = sorted(output_labels.glob("*.txt"))
    bad_output_labels = 0
    for label in materialized_labels:
        try:
            parse_label(label)
        except RuntimeError:
            bad_output_labels += 1
    output_pairs_match = (
        {image.stem for image in materialized_images}
        == {label.stem for label in materialized_labels}
    )
    effective_paths_unique = len(train_index) == len(set(train_index))

    eval_after = evaluation_snapshot(v7, v7_summary)
    v7_train_inventory_after = inventory_digest(
        (v7 / "images" / "train", v7 / "labels" / "train")
    )
    eval_unchanged_during_build = eval_before == eval_after
    v7_train_unchanged = v7_train_inventory_before == v7_train_inventory_after

    accepted_source_classes = Counter(
        int(row["class_id"]) for row in accepted_representatives
    )
    representative_split_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for row in representative_rows:
        representative_split_counts[SOURCE_NAMES[int(row["class_id"])]][
            str(row["split"])
        ] += 1

    build_checks = {
        "all_v7_figshare_train_excluded": len(figshare_v7_images)
        == expected_figshare_train,
        "accepted_set_exactly_safe_train_representatives": accepted_keys
        == expected_accepted,
        "publisher_val_added_is_zero": publisher_val_added == 0
        and all(row["split"] == "train" for row in accepted_representatives),
        "drowning_source_added_is_zero": all(
            int(row["class_id"]) != 2 for row in accepted_representatives
        ),
        "all_source_drowning_quarantined": len(quarantine_rows)
        == source_class_counts[2],
        "safe_mapping_only": set(accepted_source_classes).issubset(SAFE_SOURCE_MAP),
        "full_figshare_source_accounted_for": len(figshare_decisions)
        == int(audit_summary["images"]),
        "effective_paths_unique": effective_paths_unique,
        "materialized_image_label_counts_match": len(materialized_images)
        == len(materialized_labels)
        == len(train_index),
        "materialized_image_label_stems_match": output_pairs_match,
        "materialized_labels_valid": bad_output_labels == 0,
        "locked_evaluation_matches_v7_summary": all(
            row["matches_v7_summary"] for row in eval_after.values()
        ),
        "locked_evaluation_unchanged_during_build": eval_unchanged_during_build,
        "v7_train_inventory_unchanged_during_build": v7_train_unchanged,
        "output_contains_train_only": not any(
            (output / "images" / split).exists()
            or (output / "labels" / split).exists()
            for split in ("val", "test", "external_val")
        ),
        "development_yaml_has_train_and_val_only": (
            "train:" in yaml_text
            and "val:" in yaml_text
            and "test:" not in yaml_text
            and "external_val:" not in yaml_text
            and "locked" not in yaml_text.lower()
        ),
        "training_not_started_by_builder": True,
    }
    build_gate_pass = all(build_checks.values())

    gate_report = {
        "status": "DATA_BUILD_GATE_PASSED_TRAINING_NOT_RUN"
        if build_gate_pass
        else "DATA_BUILD_GATE_FAILED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "build_gate_pass": build_gate_pass,
        "checks": build_checks,
        "experiment_gate": {
            "status": "NOT_EVALUATED_NO_TRAINING_RUN",
            "selection_dataset": "fixed v7 val only",
            "locked_confirmatory_test": "must remain unopened during candidate selection",
            "baseline": {
                "val_mAP50": 0.524,
                "passive_recall": 24 / 53,
                "passive_true_positives": 24,
                "passive_ground_truth": 53,
                "total_false_positives": 97,
            },
            "minimum_candidate_thresholds": {
                "val_mAP50_at_least": 0.524,
                "passive_recall_absolute_gain_at_least": 0.03,
                "passive_true_positives_at_least": 26,
                "total_false_positives_at_most": 102,
            },
            "candidate_metrics": None,
            "eligible_for_claims": False,
        },
    }
    (report / "gate_report.json").write_text(
        json.dumps(gate_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "status": gate_report["status"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "v7_physical_dataset_modified": False,
            "v6_physical_dataset_modified": False,
            "legacy_figshare_v2_train_policy": "exclude_all",
            "figshare_admission": "representative_manifest AND publisher_split=train",
            "source_to_project_mapping": {
                "Swimming(0)": "swimming(2)",
                "Struggling(1)": "active_drowning(0)",
                "Drowning(2)": "quarantine_no_automatic_mapping",
            },
            "publisher_val_policy": "never_add_to_train",
            "nonfig_passive_containing_repeats": args.passive_repeats,
            "other_repeats": args.other_repeats,
            "replay_materialization": "unique paths; no repeated text paths",
        },
        "inputs": {
            "source_v7": str(v7),
            "v7_summary": str(v7_summary_path),
            "figshare_root": str(figshare_root),
            "figshare_audit_summary": str(audit_summary_path),
            "representative_manifest": str(representatives_path),
            "v7_train_images": len(v7_images),
            "v7_figshare_v2_images_excluded": len(figshare_v7_images),
            "v7_nonfig_images_retained": len(nonfig_images),
            "legacy_figshare_mapped_instances_excluded": class_counts_named(
                old_figshare_instances
            ),
        },
        "figshare_source_audit": {
            "total_images": len(figshare_decisions),
            "split_counts": dict(sorted(source_split_counts.items())),
            "class_counts": {
                SOURCE_NAMES[class_id]: source_class_counts[class_id]
                for class_id in SOURCE_NAMES
            },
            "representative_rows": len(representative_rows),
            "representative_split_counts_by_class": {
                key: dict(value)
                for key, value in sorted(representative_split_counts.items())
            },
            "accepted_train_representatives": {
                SOURCE_NAMES[class_id]: accepted_source_classes[class_id]
                for class_id in sorted(accepted_source_classes)
            },
            "accepted_total": len(accepted_representatives),
            "publisher_val_total": source_split_counts["val"],
            "publisher_val_added": publisher_val_added,
            "drowning_quarantined_full_source": len(quarantine_rows),
            "drowning_representatives_quarantined": sum(
                int(row["class_id"]) == 2 for row in representative_rows
            ),
        },
        "candidate_view": {
            "physical_unique_images": len(candidate_rows),
            "physical_unique_labels": len(candidate_rows),
            "physical_class_instances": class_counts_named(physical_counter),
            "physical_class_image_presence": class_counts_named(physical_presence),
            "physical_source_group_images": dict(sorted(physical_source_groups.items())),
            "passive_containing_nonfig_images": passive_containing_nonfig,
            "replay_policy_physical_images": dict(sorted(replay_policy_counts.items())),
            "effective_samples": len(train_index),
            "effective_class_instances": class_counts_named(effective_counter),
            "effective_class_image_presence": class_counts_named(effective_presence),
            "effective_source_group_samples": dict(sorted(effective_source_groups.items())),
            "effective_paths_unique": effective_paths_unique,
            "materialization_methods": dict(sorted(materialization_methods.items())),
        },
        "outputs": {
            "materialized_dataset_root": str(output),
            "candidate_index": str(report / "candidate_index.csv"),
            "effective_train_index": str(index_path),
            "effective_train_index_sha256": sha256(index_path),
            "provenance": str(report / "provenance.csv"),
            "figshare_decision_manifest": str(
                report / "figshare_decision_manifest.csv"
            ),
            "quarantine_manifest": str(report / "quarantine_manifest.csv"),
            "gate_report": str(report / "gate_report.json"),
            "data_yaml": str(yaml_path),
            "data_yaml_sha256": sha256(yaml_path),
        },
        "immutability": {
            "v7_train_inventory_before": {
                "sha256": v7_train_inventory_before[0],
                "files": v7_train_inventory_before[1],
            },
            "v7_train_inventory_after": {
                "sha256": v7_train_inventory_after[0],
                "files": v7_train_inventory_after[1],
            },
            "v7_train_unchanged": v7_train_unchanged,
            "locked_evaluation": eval_after,
            "locked_evaluation_unchanged_during_build": eval_unchanged_during_build,
        },
        "training": {
            "started": False,
            "metrics_available": False,
            "next_action": "Run a controlled candidate training/evaluation only after this data gate is accepted.",
        },
    }
    (report / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if not build_gate_pass:
        raise RuntimeError(f"Data build gate failed; inspect {report / 'gate_report.json'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
