"""Expand canonical passive-review decisions to physical train images.

This audit is intentionally read-only with respect to all datasets.  It reads
only the conservative *training* provenance represented in the existing
medium-passive audit, expands 82 canonical decisions to 98 physical variants,
and records safe image- and label-level actions for a future clean view.

It does not inspect validation, test, external, or locked data, does not edit
labels, and does not launch training.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PASSIVE_INSTANCES = (
    ROOT
    / "reports"
    / "drowning_v8_conservative_passive_scale_audit_v2"
    / "passive_instances.csv"
)
REVIEWED_CANONICAL = (
    ROOT
    / "reports"
    / "drowning_v8_medium_passive_semantic_review_v1"
    / "reviewed_manifest.csv"
)
REPORT = (
    ROOT
    / "reports"
    / "drowning_v8_medium_passive_physical_cleanup_audit_v1"
)

EXPECTED_CANONICAL = 82
EXPECTED_PHYSICAL = 98
DECISION_TO_IMAGE_ACTION = {
    "retain_passive_high_confidence": "retain_image_unchanged_in_next_clean_view",
    "exclude_visible_nonpassive_behavior": "exclude_entire_image_from_next_clean_view",
    "quarantine_ambiguous": "quarantine_entire_image_outside_training",
}
DECISION_TO_TARGET_ACTION = {
    "retain_passive_high_confidence": "keep_reviewed_target_as_class_1_passive",
    "exclude_visible_nonpassive_behavior": "exclude_with_image_do_not_relabel_from_single_frame",
    "quarantine_ambiguous": "quarantine_with_image_pending_temporal_evidence",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def canonical_frame_key(path: str) -> str:
    stem = Path(path).stem
    stem = re.sub(r"__[0-9a-fA-F]{8,64}$", "", stem)
    stem = re.sub(r"\.rf\.[0-9a-fA-F]{16,64}$", "", stem)
    stem = re.sub(r"_rf_[0-9a-fA-F]{16,64}$", "", stem)
    return stem


def assert_train_path(path: Path, kind: str) -> None:
    """Reject accidental access outside an explicit images/train or labels/train path."""
    lowered = [part.lower() for part in path.parts]
    if not any(
        lowered[index] == kind and lowered[index + 1] == "train"
        for index in range(len(lowered) - 1)
    ):
        raise RuntimeError(f"Refusing non-train {kind} path: {path}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_yolo(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"Expected detection-format YOLO line with five fields in {path}: {line}"
            )
        class_float = float(parts[0])
        class_id = int(class_float)
        if class_float != class_id or class_id < 0:
            raise ValueError(f"Invalid class id in {path}: {line}")
        x, y, width, height = map(float, parts[1:])
        if not all(math.isfinite(value) for value in (x, y, width, height)):
            raise ValueError(f"Non-finite box in {path}: {line}")
        structurally_valid = (
            0 <= x <= 1
            and 0 <= y <= 1
            and 0 < width <= 1
            and 0 < height <= 1
        )
        contained_in_image = (
            x - width / 2 >= -1e-6
            and y - height / 2 >= -1e-6
            and x + width / 2 <= 1 + 1e-6
            and y + height / 2 <= 1 + 1e-6
        )
        records.append(
            {
                "line_number": line_number,
                "raw_line": line,
                "class_id": class_id,
                "x_center_norm": x,
                "y_center_norm": y,
                "width_norm": width,
                "height_norm": height,
                "structurally_valid": structurally_valid,
                "contained_in_image": contained_in_image,
            }
        )
    if not records:
        raise ValueError(f"Empty label file: {path}")
    return records


def bbox(record: dict[str, object]) -> tuple[float, float, float, float]:
    x = float(record["x_center_norm"])
    y = float(record["y_center_norm"])
    width = float(record["width_norm"])
    height = float(record["height_norm"])
    return (
        x - width / 2,
        y - height / 2,
        x + width / 2,
        y + height / 2,
    )


def iou(first: dict[str, object], second: dict[str, object]) -> float:
    left1, top1, right1, bottom1 = bbox(first)
    left2, top2, right2, bottom2 = bbox(second)
    intersection_width = max(0.0, min(right1, right2) - max(left1, left2))
    intersection_height = max(0.0, min(bottom1, bottom2) - max(top1, top2))
    intersection = intersection_width * intersection_height
    union = (
        (right1 - left1) * (bottom1 - top1)
        + (right2 - left2) * (bottom2 - top2)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def matches_target(record: dict[str, object], medium: dict[str, str]) -> bool:
    if int(record["class_id"]) != 1:
        return False
    expected = (
        float(medium["x_center_norm"]),
        float(medium["y_center_norm"]),
        float(medium["width_norm"]),
        float(medium["height_norm"]),
    )
    observed = (
        float(record["x_center_norm"]),
        float(record["y_center_norm"]),
        float(record["width_norm"]),
        float(record["height_norm"]),
    )
    return max(abs(a - b) for a, b in zip(expected, observed)) <= 1e-10


def image_line_action(
    decision: str, is_reviewed_target: bool, image_action: str
) -> str:
    if is_reviewed_target:
        return DECISION_TO_TARGET_ACTION[decision]
    if image_action == "retain_image_unchanged_in_next_clean_view":
        return "preserve_existing_label_not_semantically_reviewed_in_this_audit"
    if image_action == "exclude_entire_image_from_next_clean_view":
        return "excluded_with_image_no_line_level_relabel"
    return "quarantined_with_image_no_line_level_relabel"


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing existing report: {REPORT}")

    canonical_rows = read_csv(REVIEWED_CANONICAL)
    if len(canonical_rows) != EXPECTED_CANONICAL:
        raise RuntimeError(
            f"Expected {EXPECTED_CANONICAL} canonical decisions, observed {len(canonical_rows)}"
        )
    canonical_by_key: dict[str, dict[str, str]] = {}
    review_indices: set[int] = set()
    for row in canonical_rows:
        key = row["canonical_frame_key"]
        if key in canonical_by_key:
            raise RuntimeError(f"Duplicate canonical decision key: {key}")
        decision = row["semantic_decision"]
        if decision not in DECISION_TO_IMAGE_ACTION:
            raise RuntimeError(f"Unsupported semantic decision: {decision}")
        index = int(row["review_index"])
        if index in review_indices:
            raise RuntimeError(f"Duplicate review index: {index}")
        review_indices.add(index)
        canonical_by_key[key] = row
    if review_indices != set(range(1, EXPECTED_CANONICAL + 1)):
        raise RuntimeError("Canonical review indices do not cover 1--82 exactly")

    medium_rows = [
        row
        for row in read_csv(PASSIVE_INSTANCES)
        if row["scale_bin"] == "medium_2_to_8pct"
    ]
    if len(medium_rows) != EXPECTED_PHYSICAL:
        raise RuntimeError(
            f"Expected {EXPECTED_PHYSICAL} physical medium rows, observed {len(medium_rows)}"
        )

    unit_ids = [row["unit_id"] for row in medium_rows]
    source_images = [row["source_image"] for row in medium_rows]
    if len(set(unit_ids)) != EXPECTED_PHYSICAL:
        raise RuntimeError("Medium audit contains duplicate physical unit ids")
    if len(set(source_images)) != EXPECTED_PHYSICAL:
        raise RuntimeError("One physical source image has multiple medium audit rows")

    grouped_medium: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in medium_rows:
        key = canonical_frame_key(row["source_image"])
        if key not in canonical_by_key:
            raise RuntimeError(f"Physical row has no canonical decision: {key}")
        grouped_medium[key].append(row)
    if set(grouped_medium) != set(canonical_by_key):
        missing = sorted(set(canonical_by_key) - set(grouped_medium))
        raise RuntimeError(f"Canonical decisions without physical rows: {missing}")

    physical_manifest: list[dict[str, object]] = []
    label_manifest: list[dict[str, object]] = []
    canonical_manifest: list[dict[str, object]] = []
    decision_counts: Counter[str] = Counter()
    image_action_counts: Counter[str] = Counter()
    target_action_counts: Counter[str] = Counter()
    additional_class_counts: Counter[int] = Counter()
    image_hash_members: dict[str, list[dict[str, object]]] = defaultdict(list)
    declared_variant_mismatches = 0
    target_match_failures = 0
    invalid_box_lines = 0
    outside_image_box_lines = 0
    images_with_additional_labels = 0
    images_with_multiple_passive = 0
    images_with_cross_class_iou_ge_050 = 0
    images_with_exact_cross_class_box = 0

    for key in sorted(grouped_medium):
        canonical = canonical_by_key[key]
        members = sorted(grouped_medium[key], key=lambda item: item["source_image"])
        declared_variants = int(canonical["augmentation_variants"])
        if declared_variants != len(members):
            declared_variant_mismatches += 1
        representative_path = Path(canonical["source_image"])
        assert_train_path(representative_path, "images")
        if sha256(representative_path) != canonical["representative_image_sha256"]:
            raise RuntimeError(f"Representative image hash changed: {representative_path}")

        canonical_other_classes: Counter[int] = Counter()
        canonical_images_with_other = 0
        canonical_max_cross_iou = 0.0
        for medium in members:
            image_path = Path(medium["source_image"])
            source_label_path = Path(medium["source_label"])
            materialized_label_path = Path(medium["semantic_materialized_label"])
            assert_train_path(image_path, "images")
            assert_train_path(source_label_path, "labels")
            assert_train_path(materialized_label_path, "labels")
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if not materialized_label_path.is_file():
                raise FileNotFoundError(materialized_label_path)

            labels = parse_yolo(materialized_label_path)
            matches = [record for record in labels if matches_target(record, medium)]
            if len(matches) != 1:
                target_match_failures += 1
                raise RuntimeError(
                    f"Expected one exact reviewed target in {materialized_label_path}, got {len(matches)}"
                )
            target = matches[0]
            passive_count = sum(int(record["class_id"]) == 1 for record in labels)
            if passive_count > 1:
                images_with_multiple_passive += 1
            other_records = [record for record in labels if record is not target]
            if other_records:
                images_with_additional_labels += 1
                canonical_images_with_other += 1
            for record in other_records:
                class_id = int(record["class_id"])
                additional_class_counts[class_id] += 1
                canonical_other_classes[class_id] += 1

            max_cross_iou = max(
                (
                    iou(target, record)
                    for record in other_records
                    if int(record["class_id"]) != 1
                ),
                default=0.0,
            )
            canonical_max_cross_iou = max(canonical_max_cross_iou, max_cross_iou)
            exact_cross_class_box = any(
                int(record["class_id"]) != 1
                and max(
                    abs(float(record[field]) - float(target[field]))
                    for field in (
                        "x_center_norm",
                        "y_center_norm",
                        "width_norm",
                        "height_norm",
                    )
                )
                <= 1e-10
                for record in other_records
            )
            if max_cross_iou >= 0.50:
                images_with_cross_class_iou_ge_050 += 1
            if exact_cross_class_box:
                images_with_exact_cross_class_box += 1

            decision = canonical["semantic_decision"]
            image_action = DECISION_TO_IMAGE_ACTION[decision]
            target_action = DECISION_TO_TARGET_ACTION[decision]
            image_hash = sha256(image_path)
            label_hash = sha256(materialized_label_path)
            class_counts = Counter(int(record["class_id"]) for record in labels)
            all_structurally_valid = all(
                bool(record["structurally_valid"]) for record in labels
            )
            all_contained = all(bool(record["contained_in_image"]) for record in labels)
            invalid_box_lines += sum(
                not bool(record["structurally_valid"]) for record in labels
            )
            outside_image_box_lines += sum(
                not bool(record["contained_in_image"]) for record in labels
            )
            risk_flags: list[str] = []
            if len(labels) > 1:
                risk_flags.append(
                    "additional_labels_not_semantically_reviewed_in_this_audit"
                )
            if passive_count > 1:
                risk_flags.append("unreviewed_additional_passive_instance")
            if max_cross_iou >= 0.50:
                risk_flags.append("reviewed_target_overlaps_other_class_iou_ge_0.50")
            if exact_cross_class_box:
                risk_flags.append("same_box_has_conflicting_class_ids")
            if not all_structurally_valid:
                risk_flags.append("invalid_yolo_geometry")
            if not all_contained:
                risk_flags.append("box_extends_outside_image")
            if decision != "retain_passive_high_confidence":
                risk_flags.append(
                    "line_only_deletion_would_leave_reviewed_person_unlabelled"
                )

            physical_row: dict[str, object] = {
                "unit_id": medium["unit_id"],
                "canonical_frame_key": key,
                "review_index": int(canonical["review_index"]),
                "physical_variant_index": members.index(medium) + 1,
                "physical_variants_for_canonical": len(members),
                "semantic_decision": decision,
                "semantic_confidence": canonical["semantic_confidence"],
                "review_note": canonical["review_note"],
                "recommended_image_action": image_action,
                "recommended_reviewed_target_action": target_action,
                "eligible_for_next_clean_train": str(
                    image_action == "retain_image_unchanged_in_next_clean_view"
                ),
                "source_group": medium["source_group"],
                "source_image": str(image_path),
                "semantic_materialized_label": str(materialized_label_path),
                "source_image_sha256": image_hash,
                "materialized_label_sha256": label_hash,
                "reviewed_target_line_number": int(target["line_number"]),
                "label_instances_total": len(labels),
                "passive_class_1_instances": passive_count,
                "additional_label_instances": len(other_records),
                "class_counts": ";".join(
                    f"{class_id}:{count}"
                    for class_id, count in sorted(class_counts.items())
                ),
                "max_target_iou_with_other_class": f"{max_cross_iou:.8f}",
                "exact_cross_class_box_conflict": str(exact_cross_class_box),
                "all_boxes_structurally_valid": str(all_structurally_valid),
                "all_boxes_contained_in_image": str(all_contained),
                "risk_flags": ";".join(risk_flags) if risk_flags else "none",
            }
            physical_manifest.append(physical_row)
            image_hash_members[image_hash].append(physical_row)
            decision_counts[decision] += 1
            image_action_counts[image_action] += 1
            target_action_counts[target_action] += 1

            for record in labels:
                is_target = record is target
                label_manifest.append(
                    {
                        "unit_id": medium["unit_id"],
                        "canonical_frame_key": key,
                        "review_index": int(canonical["review_index"]),
                        "source_image": str(image_path),
                        "semantic_materialized_label": str(materialized_label_path),
                        "line_number": int(record["line_number"]),
                        "class_id": int(record["class_id"]),
                        "is_semantically_reviewed_medium_passive_target": str(is_target),
                        "semantic_scope": (
                            "reviewed_medium_passive_target"
                            if is_target
                            else "existing_label_not_semantically_reviewed_here"
                        ),
                        "semantic_decision": decision if is_target else "not_reviewed",
                        "recommended_line_action": image_line_action(
                            decision, is_target, image_action
                        ),
                        "effective_image_action": image_action,
                        "x_center_norm": record["x_center_norm"],
                        "y_center_norm": record["y_center_norm"],
                        "width_norm": record["width_norm"],
                        "height_norm": record["height_norm"],
                        "structurally_valid": str(record["structurally_valid"]),
                        "contained_in_image": str(record["contained_in_image"]),
                    }
                )

        canonical_manifest.append(
            {
                "review_index": int(canonical["review_index"]),
                "canonical_frame_key": key,
                "semantic_decision": canonical["semantic_decision"],
                "declared_augmentation_variants": declared_variants,
                "observed_physical_variants": len(members),
                "variant_count_matches": str(declared_variants == len(members)),
                "physical_images_with_additional_labels": canonical_images_with_other,
                "additional_class_counts": ";".join(
                    f"{class_id}:{count}"
                    for class_id, count in sorted(canonical_other_classes.items())
                )
                or "none",
                "maximum_target_iou_with_other_class": f"{canonical_max_cross_iou:.8f}",
                "recommended_image_action": DECISION_TO_IMAGE_ACTION[
                    canonical["semantic_decision"]
                ],
            }
        )

    duplicate_hash_groups = [
        members for members in image_hash_members.values() if len(members) > 1
    ]
    cross_decision_duplicate_groups = [
        members
        for members in duplicate_hash_groups
        if len({str(row["semantic_decision"]) for row in members}) > 1
    ]
    if declared_variant_mismatches:
        raise RuntimeError(
            f"Observed {declared_variant_mismatches} canonical variant-count mismatches"
        )
    if target_match_failures:
        raise RuntimeError(f"Observed {target_match_failures} target match failures")
    if images_with_multiple_passive:
        raise RuntimeError(
            "At least one physical image contains an unreviewed additional passive label"
        )
    if images_with_exact_cross_class_box:
        raise RuntimeError("At least one reviewed box has conflicting class ids")
    if invalid_box_lines:
        raise RuntimeError(f"Observed {invalid_box_lines} invalid YOLO box lines")
    if cross_decision_duplicate_groups:
        raise RuntimeError(
            "Identical physical image content received different semantic decisions"
        )

    REPORT.mkdir(parents=True)
    write_csv(REPORT / "physical_image_action_manifest.csv", physical_manifest)
    write_csv(REPORT / "label_line_action_manifest.csv", label_manifest)
    write_csv(REPORT / "canonical_expansion_audit.csv", canonical_manifest)

    canonical_decision_counts = Counter(
        row["semantic_decision"] for row in canonical_rows
    )
    physical_by_decision_with_other = Counter(
        str(row["semantic_decision"])
        for row in physical_manifest
        if int(row["additional_label_instances"]) > 0
    )
    summary = {
        "status": "PHYSICAL_CLEANUP_AUDIT_COMPLETE_ACTIONS_NOT_APPLIED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "conservative physical train images represented by the medium-scale passive audit only",
        "canonical_decisions": len(canonical_rows),
        "physical_train_images_mapped": len(physical_manifest),
        "canonical_decision_counts": dict(sorted(canonical_decision_counts.items())),
        "physical_decision_counts": dict(sorted(decision_counts.items())),
        "recommended_image_action_counts": dict(sorted(image_action_counts.items())),
        "recommended_reviewed_target_action_counts": dict(
            sorted(target_action_counts.items())
        ),
        "next_clean_view_effect_if_applied": {
            "retain_physical_images": image_action_counts[
                "retain_image_unchanged_in_next_clean_view"
            ],
            "exclude_visible_nonpassive_physical_images": image_action_counts[
                "exclude_entire_image_from_next_clean_view"
            ],
            "quarantine_ambiguous_physical_images": image_action_counts[
                "quarantine_entire_image_outside_training"
            ],
            "remove_or_quarantine_total": (
                image_action_counts["exclude_entire_image_from_next_clean_view"]
                + image_action_counts["quarantine_entire_image_outside_training"]
            ),
            "reviewed_passive_target_boxes_retained": target_action_counts[
                "keep_reviewed_target_as_class_1_passive"
            ],
        },
        "label_structure_audit": {
            "label_lines_total": len(label_manifest),
            "semantically_reviewed_medium_passive_target_lines": len(
                physical_manifest
            ),
            "additional_existing_label_lines_not_semantically_reviewed_here": (
                len(label_manifest) - len(physical_manifest)
            ),
            "images_with_additional_labels": images_with_additional_labels,
            "images_with_additional_labels_by_semantic_decision": dict(
                sorted(physical_by_decision_with_other.items())
            ),
            "additional_class_counts": {
                str(class_id): count
                for class_id, count in sorted(additional_class_counts.items())
            },
            "images_with_multiple_passive_labels": images_with_multiple_passive,
            "target_coordinate_match_failures": target_match_failures,
            "invalid_box_lines": invalid_box_lines,
            "box_lines_extending_outside_image": outside_image_box_lines,
            "images_with_target_other_class_iou_ge_0.50": images_with_cross_class_iou_ge_050,
            "images_with_exact_cross_class_box_conflict": images_with_exact_cross_class_box,
        },
        "mapping_integrity": {
            "declared_variant_count_mismatches": declared_variant_mismatches,
            "exact_duplicate_image_hash_groups": len(duplicate_hash_groups),
            "exact_duplicate_groups_with_conflicting_decisions": len(
                cross_decision_duplicate_groups
            ),
        },
        "action_policy": {
            "retain": "keep the entire image and its current materialized label unchanged",
            "exclude": "exclude the entire physical image; do not merely delete or guess a replacement class for the reviewed person from one frame",
            "quarantine": "keep the entire physical image outside training until temporal evidence resolves the behavior",
            "why_image_level": "dropping only the reviewed person box would leave a visible water person unlabeled and train a false negative; guessing active versus swimming would introduce another unsupported label",
        },
        "important_limit": "only the 98 reviewed medium-passive target boxes received semantic decisions; additional existing class labels were structurally checked but not semantically re-reviewed",
        "dataset_or_labels_modified": False,
        "training_started": False,
        "protected_splits_accessed": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# V8 medium-passive physical cleanup audit",
        "",
        "## Outcome",
        "",
        (
            f"All {EXPECTED_CANONICAL} canonical semantic decisions map exactly to "
            f"{EXPECTED_PHYSICAL} distinct physical training images. No decision has "
            "been applied to a dataset or label file."
        ),
        "",
        "| Recommended treatment | Physical images |",
        "|---|---:|",
        (
            "| Retain image and label unchanged | "
            f"{image_action_counts['retain_image_unchanged_in_next_clean_view']} |"
        ),
        (
            "| Exclude entire image: visible nonpassive behavior | "
            f"{image_action_counts['exclude_entire_image_from_next_clean_view']} |"
        ),
        (
            "| Quarantine entire image: insufficient temporal evidence | "
            f"{image_action_counts['quarantine_entire_image_outside_training']} |"
        ),
        "",
        "Canonical decisions expand from 32/26/24 to physical counts of "
        f"{decision_counts['retain_passive_high_confidence']}/"
        f"{decision_counts['exclude_visible_nonpassive_behavior']}/"
        f"{decision_counts['quarantine_ambiguous']} because some canonical frames "
        "have multiple augmentation variants.",
        "",
        "## Annotation-risk checks",
        "",
        f"- Every physical image contains exactly one class-1 passive box; the reviewed target was matched exactly in all {EXPECTED_PHYSICAL} label files.",
        f"- {images_with_additional_labels} images also contain existing non-target labels ({dict(sorted(additional_class_counts.items()))}); these lines were structurally checked but not given a new semantic judgment here.",
        f"- Cross-class target overlap at IoU >= 0.50 occurs in {images_with_cross_class_iou_ge_050} images; exact same-box class conflicts occur in {images_with_exact_cross_class_box} images.",
        f"- Invalid YOLO geometry occurs in {invalid_box_lines} lines; boxes extending outside the image occur in {outside_image_box_lines} lines.",
        f"- Exact duplicate image-content groups: {len(duplicate_hash_groups)}; groups carrying conflicting semantic decisions: {len(cross_decision_duplicate_groups)}.",
        "",
        "## Safe construction rule for the next clean view",
        "",
        "Retained images can be carried forward unchanged. For visible nonpassive targets, exclude the whole physical image unless a later temporal review supports a precise replacement class. For ambiguous targets, quarantine the whole image. Do not delete only the passive line: the visible person would become an unlabeled false negative. Do not guess between active and swimming from a single frame.",
        "",
        "The machine-readable `physical_image_action_manifest.csv` is authoritative for image selection. `label_line_action_manifest.csv` explains the effective treatment of every label line. `canonical_expansion_audit.csv` proves the 82-to-98 expansion.",
        "",
        "## Scope guard",
        "",
        "This audit read training paths only. It did not inspect validation, test, external, or locked data; did not modify a dataset or label; and did not start training.",
        "",
    ]
    (REPORT / "REPORT.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
