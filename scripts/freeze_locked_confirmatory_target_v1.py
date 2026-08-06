#!/usr/bin/env python3
"""Validate and freeze the target-centred confirmatory artifact."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "drowning_locked_confirmatory_target_v1"
REPORT = ROOT / "reports" / "locked_confirmatory_target_v1"
ANNOTATIONS = REPORT / "annotation_manifest.csv"
SOURCE_MANIFEST_INPUT = ROOT / "reports" / "locked_confirmatory_v1" / "source_manifest.csv"
SOURCE_MANIFEST_OUTPUT = REPORT / "source_manifest.csv"
YAML = ROOT / "data" / "drowning_locked_confirmatory_target_v1.yaml"
FREEZE = REPORT / "freeze_manifest.json"
STATUS = REPORT / "FINAL_STATUS.json"
EXPECTED_CLASSES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest().upper()


def main() -> int:
    if FREEZE.exists() or STATUS.exists() or SOURCE_MANIFEST_OUTPUT.exists():
        raise FileExistsError("freeze outputs already exist; locked artifact is immutable")
    with ANNOTATIONS.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty annotation manifest")

    issues: list[str] = []
    class_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    file_entries: list[dict[str, str]] = []
    image_hashes: Counter[str] = Counter()

    for row in rows:
        image_path = DATASET / row["image"]
        label_path = DATASET / row["label"]
        source_path = ROOT / row["source_image"]
        for path in (image_path, label_path, source_path):
            if not path.is_file():
                issues.append(f"missing file: {path.relative_to(ROOT)}")
        if any(not path.is_file() for path in (image_path, label_path, source_path)):
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception as error:  # noqa: BLE001 - audit should archive all failures
            issues.append(f"corrupt image {image_path.relative_to(ROOT)}: {error}")

        label_lines = label_path.read_text(encoding="utf-8-sig").splitlines()
        if len(label_lines) != 1:
            issues.append(f"expected one target label: {label_path.relative_to(ROOT)}")
            continue
        fields = label_lines[0].split()
        if len(fields) != 5:
            issues.append(f"invalid label fields: {label_path.relative_to(ROOT)}")
            continue
        class_id = int(fields[0])
        values = [float(value) for value in fields[1:]]
        if class_id != int(row["class_id"]):
            issues.append(f"class mismatch: {label_path.relative_to(ROOT)}")
        if class_id not in EXPECTED_CLASSES:
            issues.append(f"out-of-range class: {label_path.relative_to(ROOT)}")
        if not all(0.0 <= value <= 1.0 for value in values):
            issues.append(f"out-of-range coordinate: {label_path.relative_to(ROOT)}")
        if values[2] <= 0.0 or values[3] <= 0.0:
            issues.append(f"empty box: {label_path.relative_to(ROOT)}")

        current_image_hash = digest(image_path)
        current_label_hash = digest(label_path)
        current_source_hash = digest(source_path)
        if current_image_hash != row["image_sha256"]:
            issues.append(f"image digest changed: {image_path.relative_to(ROOT)}")
        if current_label_hash != row["label_sha256"]:
            issues.append(f"label digest changed: {label_path.relative_to(ROOT)}")
        if current_source_hash != row["source_sha256"]:
            issues.append(f"source digest changed: {source_path.relative_to(ROOT)}")
        image_hashes[current_image_hash] += 1
        class_counts[row["class_name"]] += 1
        source_counts[row["source_stem"]] += 1
        for kind, path, sha in (
            ("image", image_path, current_image_hash),
            ("label", label_path, current_label_hash),
        ):
            file_entries.append(
                {
                    "kind": kind,
                    "path": path.relative_to(ROOT).as_posix(),
                    "sha256": sha,
                }
            )

    duplicate_images = sorted(sha for sha, count in image_hashes.items() if count > 1)
    if duplicate_images:
        issues.append(f"exact duplicate final images: {len(duplicate_images)} hash groups")
    if len(rows) < 100:
        issues.append(f"fewer than 100 frames: {len(rows)}")
    for name in EXPECTED_CLASSES.values():
        if class_counts[name] < 30:
            issues.append(f"fewer than 30 {name} instances: {class_counts[name]}")
    if len(source_counts) < 3:
        issues.append(f"fewer than 3 source sessions: {len(source_counts)}")

    with SOURCE_MANIFEST_INPUT.open(encoding="utf-8", newline="") as handle:
        source_rows = [
            row for row in csv.DictReader(handle) if row["source_stem"] in source_counts
        ]
    if len(source_rows) != len(source_counts):
        issues.append("source manifest does not cover every retained source")
    with SOURCE_MANIFEST_OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)

    supporting_files = [
        ANNOTATIONS,
        SOURCE_MANIFEST_OUTPUT,
        YAML,
        REPORT.parent / "locked_confirmatory_v2" / "ANNOTATION_PROTOCOL.md",
        REPORT.parent / "locked_confirmatory_v3" / "TARGET_CROP_AMENDMENT.md",
        REPORT / "geometry_exclusions.csv",
        REPORT / "overlay_review" / "review_index.csv",
    ]
    for path in supporting_files:
        if not path.is_file():
            issues.append(f"missing supporting file: {path.relative_to(ROOT)}")
            continue
        file_entries.append(
            {
                "kind": "support",
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": digest(path),
            }
        )

    file_entries.sort(key=lambda item: (item["path"], item["kind"]))
    master = hashlib.sha256()
    for item in file_entries:
        master.update(
            f'{item["kind"]}\t{item["path"]}\t{item["sha256"]}\n'.encode("utf-8")
        )
    freeze_payload = {
        "artifact": "drowning_locked_confirmatory_target_v1",
        "frozen_on": "2026-07-26",
        "master_sha256": master.hexdigest().upper(),
        "file_count": len(file_entries),
        "files": file_entries,
    }
    FREEZE.write_text(json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")

    status = {
        "status": "FROZEN" if not issues else "AUDIT_FAILED",
        "automated_geometry_issues": len(issues),
        "issues": issues,
        "images": len(rows),
        "instances": len(rows),
        "class_counts": dict(class_counts),
        "source_counts": dict(source_counts),
        "independent_source_sessions": len(source_counts),
        "exact_duplicate_image_groups": len(duplicate_images),
        "semantic_review_passes": 2,
        "overlay_geometry_review_complete": True,
        "review_provenance": "AI-assisted same-reviewer pass; not independent human annotation",
        "drowning_model_feedback_used_before_freeze": False,
        "evaluation_scope": "source-independent target-centred behavior instances",
        "full_scene_claim_authorized": False,
        "active_source_limitation": "37 adjacent frames from one capture session",
        "confidence_interval_unit": "source_stem cluster",
        "master_sha256": freeze_payload["master_sha256"],
    }
    STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())

