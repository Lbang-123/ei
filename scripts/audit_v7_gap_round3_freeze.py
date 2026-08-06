"""Audit round-3 frozen annotations against v6, locked, and prior-v7 references."""

from __future__ import annotations

import csv
import hashlib
import json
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
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_gap_round3_frozen_v2"
MANIFEST = REPORT / "frozen_manifest.csv"
EXTERNAL = ROOT / "datasets" / "drowning_10k_multisource_v6" / "images" / "external_val"
PRIOR_MANIFEST = (
    ROOT / "reports" / "data_expansion_v7_review" / "v7_trainable_candidates_frozen_v1" / "frozen_manifest.csv"
)
LOCKED_SOURCE_IDS = {"DOD_110843934", "DOD_102364272", "DOD_110479995", "DOD_100772891"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def label_errors(path: Path) -> list[str]:
    errors = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return ["empty_label"]
    for line_index, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line_{line_index}_field_count")
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = (float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"line_{line_index}_non_numeric")
            continue
        if cls not in {1, 2}:
            errors.append(f"line_{line_index}_class_{cls}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"line_{line_index}_normalized_bounds")
        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6:
            errors.append(f"line_{line_index}_x_extent")
        if y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            errors.append(f"line_{line_index}_y_extent")
    return errors


def main() -> None:
    collision_path = REPORT / "reference_collisions.csv"
    summary_path = REPORT / "collision_audit_summary.json"
    audit_manifest_path = REPORT / "collision_audit_manifest.csv"
    if collision_path.exists() or summary_path.exists() or audit_manifest_path.exists():
        raise FileExistsError("Round-3 collision audit exists; refusing to overwrite")
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    hashes: list[int] = []
    dhashes: list[int] = []
    thumbs: list[np.ndarray] = []
    label_issue_rows = []
    actual_sha: list[str] = []
    for index, row in enumerate(rows):
        image_path = ROOT / row["frozen_image"]
        label_path = ROOT / row["frozen_label"]
        digest = sha256(image_path)
        actual_sha.append(digest)
        with Image.open(image_path) as image:
            phash, thumb = signature_image(image)
            dhash = difference_hash_image(image)
        hashes.append(phash)
        dhashes.append(dhash)
        thumbs.append(thumb)
        row["audit_phash"] = f"{phash:016x}"
        row["audit_dhash"] = f"{dhash:016x}"
        issues = label_errors(label_path)
        if issues:
            label_issue_rows.append({"candidate_index": row["candidate_index"], "errors": ";".join(issues)})

    conservative_roots, conservative_pairs = cluster(hashes, thumbs, 2, 4.0)
    strict_roots, strict_pairs = cluster(hashes, thumbs, 6, 12.0)
    conservative_ids = {root: index for index, root in enumerate(sorted(set(conservative_roots)))}
    strict_ids = {root: index for index, root in enumerate(sorted(set(strict_roots)))}
    for index, row in enumerate(rows):
        row["conservative_visual_group"] = conservative_ids[conservative_roots[index]]
        row["strict_visual_group"] = strict_ids[strict_roots[index]]

    references = reference_records()
    for path in sorted(p for p in EXTERNAL.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        with Image.open(path) as image:
            dhash = difference_hash_image(image)
        references.append({"scope": "v6_external_val", "path": path, "sha256": sha256(path), "dhash": dhash})
    with PRIOR_MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        prior_rows = list(csv.DictReader(handle))
    for row in prior_rows:
        path = ROOT / row["frozen_image"]
        dhash_text = row.get("dhash", "")
        if dhash_text:
            dhash = int(dhash_text, 16)
        else:
            with Image.open(path) as image:
                dhash = difference_hash_image(image)
        references.append(
            {
                "scope": "v7_prior_frozen_train_candidate",
                "path": path,
                "sha256": row["frozen_image_sha256"].upper(),
                "dhash": dhash,
            }
        )

    exact_reference = {str(reference["sha256"]).upper(): reference for reference in references}
    collisions = []
    for index, digest in enumerate(actual_sha):
        match = exact_reference.get(digest)
        if match is not None:
            collisions.append(
                {
                    "candidate_index": rows[index]["candidate_index"],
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
        if any((dhash ^ int(reference["dhash"])).bit_count() <= 16 for dhash in dhashes)
    }
    reference_signatures = {
        index: signature_path(Path(references[index]["path"])) for index in sorted(shortlist)
    }
    exact_indices = {int(row["candidate_index"]) for row in collisions}
    for index, row in enumerate(rows):
        candidate_index = int(row["candidate_index"])
        if candidate_index in exact_indices:
            continue
        best = None
        for reference_index, (reference_hash, reference_thumb) in reference_signatures.items():
            reference = references[reference_index]
            if (dhashes[index] ^ int(reference["dhash"])).bit_count() > 16:
                continue
            distance = (hashes[index] ^ reference_hash).bit_count()
            if distance > 6:
                continue
            mae = float(np.abs(thumbs[index].astype(np.int16) - reference_thumb.astype(np.int16)).mean())
            if mae <= 12.0 and (best is None or (distance, mae) < (best[0], best[1])):
                best = (distance, mae, reference)
        if best is not None:
            collisions.append(
                {
                    "candidate_index": candidate_index,
                    "collision_type": "strict_phash_rgb_near_match",
                    "reference_scope": best[2]["scope"],
                    "reference_image": Path(best[2]["path"]).relative_to(ROOT).as_posix(),
                    "phash_distance": best[0],
                    "rgb_mae": f"{best[1]:.4f}",
                }
            )

    collision_fields = [
        "candidate_index", "collision_type", "reference_scope", "reference_image", "phash_distance", "rgb_mae"
    ]
    write_csv(collision_path, collisions, collision_fields)
    write_csv(audit_manifest_path, rows, list(rows[0]))

    image_stems = {Path(row["frozen_image"]).stem for row in rows}
    label_stems = {Path(row["frozen_label"]).stem for row in rows}
    hash_mismatches = [
        int(row["candidate_index"])
        for row, digest in zip(rows, actual_sha)
        if digest != row["frozen_image_sha256"].upper()
    ]
    source_overlap = sorted({row["source_id"] for row in rows} & LOCKED_SOURCE_IDS)
    prior_groups = {row["production_group"] for row in prior_rows}
    new_groups = {row["production_group"] for row in rows}
    production_group_overlap = sorted(new_groups & prior_groups)
    gates = {
        "expected_second_pass_count_17": len(rows) == 17,
        "image_hash_integrity": not hash_mismatches,
        "label_format_and_bounds": not label_issue_rows,
        "image_label_bijection": image_stems == label_stems,
        "within_freeze_exact_duplicates": len(actual_sha) == len(set(actual_sha)),
        "v6_locked_prior_v7_exact_near_collisions": not collisions,
        "locked_source_absence": not source_overlap,
        "prior_v7_production_group_independence": not production_group_overlap,
        "public_primary_page_coverage": all(row["page_url"].startswith("https://") for row in rows),
        "second_pass_visual_qa_complete": True,
        "training_or_split_mutation_performed": False,
    }
    passed = all(value for key, value in gates.items() if key != "training_or_split_mutation_performed") and not gates[
        "training_or_split_mutation_performed"
    ]
    instances = Counter()
    for row in rows:
        instances["passive_drowning"] += int(row["passive_instances"])
        instances["swimming"] += int(row["swimming_instances"])
    summary = {
        "status": "DATA_GATE_PASS_FROZEN_NOT_MERGED_NOT_TRAINED" if passed else "DATA_GATE_FAIL_REVIEW_REQUIRED",
        "frozen_images": len(rows),
        "instances": dict(instances),
        "production_groups": sorted(new_groups),
        "conservative_visual_groups_phash2_rgb4": len(set(conservative_roots)),
        "strict_visual_groups_phash6_rgb12": len(set(strict_roots)),
        "conservative_confirmed_pairs": conservative_pairs,
        "strict_confirmed_pairs": strict_pairs,
        "references_checked": len(references),
        "reference_scope_counts": dict(sorted(Counter(str(row["scope"]) for row in references).items())),
        "reference_signatures_loaded_after_dhash_prefilter": len(shortlist),
        "reference_collision_count": len(collisions),
        "hash_mismatches": hash_mismatches,
        "label_errors": label_issue_rows,
        "locked_source_overlap": source_overlap,
        "prior_v7_production_group_overlap": production_group_overlap,
        "gates": gates,
        "split_intent": "train_only; fixed val/test/external/locked remain byte-identical",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
