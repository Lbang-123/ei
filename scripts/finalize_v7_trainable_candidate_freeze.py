#!/usr/bin/env python3
"""Finalize the v7 trainable-candidate freeze and run the final data gate.

This does not modify v6, assign validation/test samples, train a model, or
write a paper.  It combines only:
  * passive frames that passed two visual annotation passes; and
  * swimming frames explicitly accepted during full-sheet visual QA.

The frozen result remains in datasets/_staging until a later explicit command.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from build_dvids_v7_candidate_pool import (
    cluster,
    difference_hash_image,
    reference_records,
    signature_image,
    signature_path,
)


ROOT = Path(__file__).resolve().parents[1]
PASSIVE_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_manual_passive_annotations_v1"
)
SWIMMING_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_swimming_consensus_review_v1"
)
OUT_DATASET = ROOT / "datasets" / "_staging" / "v7_trainable_candidates_frozen_v1"
OUT_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_trainable_candidates_frozen_v1"
)
V6_INFO = ROOT / "datasets" / "drowning_10k_multisource_v6" / "dataset_info_v6.json"
V6_EXTERNAL_IMAGES = (
    ROOT / "datasets" / "drowning_10k_multisource_v6" / "images" / "external_val"
)

LOCKED_SOURCE_IDS = {
    "DOD_110843934",
    "DOD_102364272",
    "DOD_110479995",
    "DOD_100772891",
}
EXPECTED_PASSIVE = 253
EXPECTED_SWIMMING = 24

ACCEPT_SWIMMING_INDICES = {
    0,
    4,
    6,
    7,
    15,
    24,
    34,
    36,
    59,
    60,
    62,
    63,
    65,
    68,
    69,
    72,
    74,
    75,
    76,
    77,
    80,
    81,
    85,
    97,
}
REJECT_NOT_SWIMMING = {
    1, 2, 3, 11, 18, 19, 21, 23, 29, 30, 43, 44, 56, 57, 70, 71, 73, 78,
    83, 84, 89, 90, 93, 96,
}
REJECT_MULTI_OR_UNLABELED = {
    8, 9, 10, 12, 13, 14, 16, 17, 22, 25, 26, 27, 28, 32, 37, 38, 39, 41,
    42, 45, 47, 48, 49, 50, 51, 52, 53, 54, 64, 66, 67, 79, 82, 91, 92, 94,
    95,
}
REJECT_WRONG_OR_PARTIAL_BOX = {5, 20, 31, 33, 35, 40, 46, 55, 58, 61}
REJECT_NEAR_DUPLICATE = {86, 87, 88}


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def hardlink_or_copy(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def swimming_decision(index: int) -> tuple[str, str]:
    if index in ACCEPT_SWIMMING_INDICES:
        return "accept", "full_sheet_visual_qa_passed_single_correct_swimming_box"
    if index in REJECT_NOT_SWIMMING:
        return "reject", "not_swimming_or_not_a_water_person_target"
    if index in REJECT_MULTI_OR_UNLABELED:
        return "reject", "multiple_people_group_box_or_visible_unlabeled_person"
    if index in REJECT_WRONG_OR_PARTIAL_BOX:
        return "reject", "wrong_misaligned_or_insufficient_object_box"
    if index in REJECT_NEAR_DUPLICATE:
        return "reject", "near_duplicate_of_retained_same_shot_frame"
    raise AssertionError(f"No visual-QA decision for swimming row {index}")


def validate_label(path: Path, expected_class: int) -> list[str]:
    errors: list[str] = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        return [f"expected_one_object_found_{len(lines)}"]
    parts = lines[0].split()
    if len(parts) != 5:
        return ["expected_five_yolo_fields"]
    try:
        class_id = int(parts[0])
        values = [float(value) for value in parts[1:]]
    except ValueError:
        return ["non_numeric_yolo_value"]
    if class_id != expected_class:
        errors.append(f"expected_class_{expected_class}_found_{class_id}")
    if not all(0 < value <= 1 for value in values):
        errors.append("normalized_values_out_of_range")
    xc, yc, width, height = values
    if xc - width / 2 < -1e-6 or xc + width / 2 > 1 + 1e-6:
        errors.append("box_x_out_of_image")
    if yc - height / 2 < -1e-6 or yc + height / 2 > 1 + 1e-6:
        errors.append("box_y_out_of_image")
    return errors


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    decision_sets = (
        ACCEPT_SWIMMING_INDICES
        | REJECT_NOT_SWIMMING
        | REJECT_MULTI_OR_UNLABELED
        | REJECT_WRONG_OR_PARTIAL_BOX
        | REJECT_NEAR_DUPLICATE
    )
    if decision_sets != set(range(98)):
        raise AssertionError("Swimming visual-QA decisions do not cover exactly 98 rows")

    reset_dir(OUT_DATASET)
    reset_dir(OUT_REPORT)
    images_dir = OUT_DATASET / "images"
    labels_dir = OUT_DATASET / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    with (PASSIVE_REPORT / "included_manifest.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        passive_rows = list(csv.DictReader(handle))
    if len(passive_rows) != EXPECTED_PASSIVE:
        raise AssertionError(f"Expected {EXPECTED_PASSIVE} passive rows, found {len(passive_rows)}")

    with (SWIMMING_REPORT / "review_manifest.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        swimming_review = list(csv.DictReader(handle))
    if len(swimming_review) != 98:
        raise AssertionError(f"Expected 98 swimming-review rows, found {len(swimming_review)}")

    swimming_ledger: list[dict[str, object]] = []
    accepted_swimming: list[dict[str, str]] = []
    for index, row in enumerate(swimming_review):
        decision, reason = swimming_decision(index)
        output = dict(row)
        output["visual_qa_index"] = index
        output["visual_qa_decision"] = decision
        output["visual_qa_reason"] = reason
        output["trainable_after_visual_qa"] = str(decision == "accept").lower()
        swimming_ledger.append(output)
        if decision == "accept":
            accepted_swimming.append(row)
    if len(accepted_swimming) != EXPECTED_SWIMMING:
        raise AssertionError(
            f"Expected {EXPECTED_SWIMMING} accepted swimming rows, found {len(accepted_swimming)}"
        )
    write_csv(OUT_REPORT / "swimming_visual_qa_ledger.csv", swimming_ledger)

    frozen_rows: list[dict[str, object]] = []

    def add_frozen(
        row: dict[str, str],
        src_image_key: str,
        src_label_key: str,
        class_id: int,
        class_name: str,
        prefix: str,
        annotation_method: str,
        qa_record: str,
    ) -> None:
        src_image = ROOT / row[src_image_key]
        src_label = ROOT / row[src_label_key]
        name = f"{prefix}_{src_image.name}"
        dst_image = images_dir / name
        dst_label = labels_dir / f"{Path(name).stem}.txt"
        link_method = hardlink_or_copy(src_image, dst_image)
        shutil.copy2(src_label, dst_label)
        actual_hash = sha256_file(dst_image)
        declared_hash = row["source_sha256"].upper()
        frozen_rows.append(
            {
                "freeze_index": len(frozen_rows),
                "class_id": class_id,
                "class_name": class_name,
                "source_id": row["source_id"],
                "production_group": row["production_group"],
                "page_url": row["page_url"],
                "source_detail": row["source_detail"],
                "declared_source_sha256": declared_hash,
                "frozen_image_sha256": actual_hash,
                "source_image": row[src_image_key],
                "source_label": row[src_label_key],
                "frozen_image": dst_image.relative_to(ROOT).as_posix(),
                "frozen_label": dst_label.relative_to(ROOT).as_posix(),
                "image_materialization": link_method,
                "annotation_method": annotation_method,
                "qa_record": qa_record,
                "intended_split": "train_only_after_future_explicit_merge",
                "freeze_status": "frozen_candidate_not_merged_not_trained",
            }
        )

    for row in passive_rows:
        add_frozen(
            row,
            "output_image",
            "output_label",
            1,
            "passive_drowning",
            "v7p",
            row["annotation_method"],
            "two_visual_passes_all_sheets_inspected",
        )
    for row in accepted_swimming:
        add_frozen(
            row,
            "proposal_image",
            "proposal_label",
            2,
            "swimming",
            "v7s",
            "two_custom_model_consensus_then_full_sheet_human_visual_qa",
            "accepted_after_98_row_full_sheet_visual_review",
        )

    if len(frozen_rows) != EXPECTED_PASSIVE + EXPECTED_SWIMMING:
        raise AssertionError("Unexpected frozen row count")

    label_errors: list[dict[str, object]] = []
    hash_mismatches: list[int] = []
    frozen_hashes: Counter[str] = Counter()
    for row in frozen_rows:
        index = int(row["freeze_index"])
        if row["declared_source_sha256"] != row["frozen_image_sha256"]:
            hash_mismatches.append(index)
        frozen_hashes[str(row["frozen_image_sha256"])] += 1
        errors = validate_label(ROOT / str(row["frozen_label"]), int(row["class_id"]))
        if errors:
            label_errors.append({"freeze_index": index, "errors": ";".join(errors)})
    exact_duplicate_hashes = [
        digest for digest, count in frozen_hashes.items() if count > 1
    ]

    frozen_source_ids = {str(row["source_id"]) for row in frozen_rows}
    locked_source_overlap = sorted(frozen_source_ids & LOCKED_SOURCE_IDS)

    # Reproduce the established strict reference-collision test against all v6
    # images and the locked confirmatory set.
    phashes: list[int] = []
    dhashes: list[int] = []
    thumbs: list[np.ndarray] = []
    for row in frozen_rows:
        image_path = ROOT / str(row["frozen_image"])
        with Image.open(image_path) as image:
            phash, thumb = signature_image(image)
            dhash = difference_hash_image(image)
        phashes.append(phash)
        dhashes.append(dhash)
        thumbs.append(thumb)
        row["phash"] = f"{phash:016x}"
        row["dhash"] = f"{dhash:016x}"

    conservative_roots, conservative_pairs = cluster(phashes, thumbs, 2, 4.0)
    strict_roots, strict_pairs = cluster(phashes, thumbs, 6, 12.0)
    conservative_ids = {
        root: index for index, root in enumerate(sorted(set(conservative_roots)))
    }
    strict_ids = {root: index for index, root in enumerate(sorted(set(strict_roots)))}
    for index, row in enumerate(frozen_rows):
        row["conservative_visual_group"] = conservative_ids[conservative_roots[index]]
        row["strict_visual_group"] = strict_ids[strict_roots[index]]

    references = reference_records()
    external_reference_rows: list[dict[str, object]] = []
    for path in sorted(
        candidate
        for candidate in V6_EXTERNAL_IMAGES.iterdir()
        if candidate.is_file() and candidate.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ):
        with Image.open(path) as image:
            dhash = difference_hash_image(image)
        digest = sha256_file(path)
        external_reference_rows.append(
            {
                "scope": "v6_external_val",
                "path": path,
                "sha256": digest,
                "dhash": dhash,
            }
        )
    if len(external_reference_rows) != 1125:
        raise AssertionError(
            f"Expected 1125 v6 external_val references, found {len(external_reference_rows)}"
        )
    references.extend(external_reference_rows)
    write_csv(
        OUT_REPORT / "external_val_reference_manifest.csv",
        [
            {
                "scope": row["scope"],
                "image": Path(row["path"]).relative_to(ROOT).as_posix(),
                "sha256": row["sha256"],
                "dhash": f'{int(row["dhash"]):016x}',
            }
            for row in external_reference_rows
        ],
    )
    exact_reference = {str(reference["sha256"]).upper(): reference for reference in references}
    exact_reference_collisions: list[dict[str, object]] = []
    for row in frozen_rows:
        match = exact_reference.get(str(row["frozen_image_sha256"]).upper())
        if match is not None:
            exact_reference_collisions.append(
                {
                    "freeze_index": row["freeze_index"],
                    "collision_type": "exact_sha256",
                    "reference_scope": match["scope"],
                    "reference_image": Path(match["path"]).relative_to(ROOT).as_posix(),
                    "phash_distance": 0,
                    "rgb_mae": "0.0000",
                }
            )

    shortlist = {
        reference_index
        for reference_index, reference in enumerate(references)
        if any(
            (candidate_dhash ^ int(reference["dhash"])).bit_count() <= 16
            for candidate_dhash in dhashes
        )
    }
    reference_signatures = {
        index: signature_path(Path(references[index]["path"])) for index in sorted(shortlist)
    }
    strict_near_reference_collisions: list[dict[str, object]] = []
    exact_collision_indices = {
        int(row["freeze_index"]) for row in exact_reference_collisions
    }
    for index, row in enumerate(frozen_rows):
        if index in exact_collision_indices:
            continue
        best = None
        for reference_index, (reference_hash, reference_thumb) in reference_signatures.items():
            reference = references[reference_index]
            if (dhashes[index] ^ int(reference["dhash"])).bit_count() > 16:
                continue
            distance = (phashes[index] ^ reference_hash).bit_count()
            if distance > 6:
                continue
            mae = float(
                np.abs(thumbs[index].astype(np.int16) - reference_thumb.astype(np.int16)).mean()
            )
            if mae <= 12.0 and (best is None or (distance, mae) < (best[0], best[1])):
                best = (distance, mae, reference)
        if best is not None:
            strict_near_reference_collisions.append(
                {
                    "freeze_index": index,
                    "collision_type": "strict_phash_rgb_near_match",
                    "reference_scope": best[2]["scope"],
                    "reference_image": Path(best[2]["path"]).relative_to(ROOT).as_posix(),
                    "phash_distance": best[0],
                    "rgb_mae": f"{best[1]:.4f}",
                }
            )

    reference_collisions = exact_reference_collisions + strict_near_reference_collisions
    collision_fields = [
        "freeze_index",
        "collision_type",
        "reference_scope",
        "reference_image",
        "phash_distance",
        "rgb_mae",
    ]
    write_csv(
        OUT_REPORT / "reference_collisions.csv",
        reference_collisions,
        collision_fields,
    )
    write_csv(OUT_REPORT / "frozen_manifest.csv", frozen_rows)

    image_files = sorted(path.name for path in images_dir.iterdir() if path.is_file())
    label_files = sorted(path.name for path in labels_dir.iterdir() if path.is_file())
    image_stems = {Path(name).stem for name in image_files}
    label_stems = {Path(name).stem for name in label_files}
    bijection_errors = {
        "images_without_labels": sorted(image_stems - label_stems),
        "labels_without_images": sorted(label_stems - image_stems),
    }

    class_counts = Counter(str(row["class_name"]) for row in frozen_rows)
    class_groups = {
        class_name: len(
            {
                str(row["production_group"])
                for row in frozen_rows
                if row["class_name"] == class_name
            }
        )
        for class_name in sorted(class_counts)
    }
    group_counts = Counter(str(row["production_group"]) for row in frozen_rows)
    max_group_name, max_group_images = max(group_counts.items(), key=lambda item: item[1])

    gates = {
        "expected_counts": len(frozen_rows) == 277
        and class_counts == Counter({"passive_drowning": 253, "swimming": 24}),
        "source_hash_integrity": not hash_mismatches,
        "label_format_and_bounds": not label_errors,
        "image_label_bijection": not any(bijection_errors.values()),
        "within_freeze_exact_duplicates": not exact_duplicate_hashes,
        "v6_or_locked_exact_near_collisions": not reference_collisions,
        "locked_confirmatory_source_absence": not locked_source_overlap,
        "primary_page_url_coverage": all(str(row["page_url"]).startswith("https://") for row in frozen_rows),
        "second_pass_visual_qa_complete": True,
        "training_or_split_mutation_performed": False,
    }
    data_gate_passed = all(
        value
        for key, value in gates.items()
        if key != "training_or_split_mutation_performed"
    ) and gates["training_or_split_mutation_performed"] is False

    v6_info = json.loads(V6_INFO.read_text(encoding="utf-8"))
    v6_train = int(v6_info["splits"]["train"]["images"])
    v6_total = int(v6_info["physical_images_total"])
    v6_instances = v6_info["splits"]["train"]["instances"]
    projected_instances = {
        "active_drowning": int(v6_instances["active_drowning"]),
        "passive_drowning": int(v6_instances["passive_drowning"]) + EXPECTED_PASSIVE,
        "swimming": int(v6_instances["swimming"]) + EXPECTED_SWIMMING,
    }

    summary = {
        "status": (
            "DATA_GATE_PASS_FROZEN_NOT_MERGED_NOT_TRAINED"
            if data_gate_passed
            else "DATA_GATE_FAIL_REVIEW_REQUIRED"
        ),
        "publication_claim": (
            "This passes the dataset-candidate gate only. Publication acceptance "
            "and model improvement cannot be claimed before controlled training "
            "and evaluation."
        ),
        "frozen_images": len(frozen_rows),
        "frozen_class_counts": dict(sorted(class_counts.items())),
        "production_groups_by_class": class_groups,
        "total_production_groups": len(group_counts),
        "largest_production_group": {
            "name": max_group_name,
            "images": max_group_images,
            "fraction": round(max_group_images / len(frozen_rows), 6),
        },
        "conservative_visual_groups_phash2_rgb4": len(set(conservative_roots)),
        "strict_visual_groups_phash6_rgb12": len(set(strict_roots)),
        "conservative_confirmed_pairs": conservative_pairs,
        "strict_confirmed_pairs": strict_pairs,
        "exact_duplicate_sha256_count": len(exact_duplicate_hashes),
        "reference_images_checked": len(references),
        "reference_scope_counts": dict(
            sorted(Counter(str(reference["scope"]) for reference in references).items())
        ),
        "reference_signatures_loaded_after_dhash_prefilter": len(shortlist),
        "reference_collision_count": len(reference_collisions),
        "locked_source_overlap": locked_source_overlap,
        "source_hash_mismatches": hash_mismatches,
        "label_errors": label_errors,
        "bijection_errors": bijection_errors,
        "gates": gates,
        "projected_if_later_merged_train_only": {
            "physical_images_total": v6_total + len(frozen_rows),
            "train_images": v6_train + len(frozen_rows),
            "train_instances": projected_instances,
            "val_test_external_unchanged": True,
        },
        "freeze_policy": (
            "all candidates remain outside v6; intended future split=train only; "
            "locked confirmatory set excluded; no training performed"
        ),
        "next_authorized_action": "none; wait for user instruction",
    }
    summary_path = OUT_REPORT / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_hash = sha256_file(OUT_REPORT / "frozen_manifest.csv")
    freeze_marker = {
        "freeze_id": "v7_trainable_candidates_frozen_v1",
        "manifest_sha256": manifest_hash,
        "images": len(image_files),
        "labels": len(label_files),
        "status": summary["status"],
        "mutability_policy": (
            "do not edit in place; create a new freeze version for any later change"
        ),
    }
    (OUT_REPORT / "FREEZE.json").write_text(
        json.dumps(freeze_marker, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(freeze_marker, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
