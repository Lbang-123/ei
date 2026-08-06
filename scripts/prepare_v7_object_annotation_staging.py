#!/usr/bin/env python3
"""Materialize the audited v7 candidates for object-label proposal inference.

The output is annotation staging only.  It is deliberately outside every
train/val/test split and does not make routing labels into ground truth.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CURRENT_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "combined_v7_curated_candidate_audit_v5"
    / "diverse_selected_manifest.csv"
)
LEGACY_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "dvids_v7_candidate_pool"
    / "diverse_subset_manifest.csv"
)
LEGACY_POOL = ROOT / "datasets" / "_staging" / "dvids_v7_candidate_pool"
OUTPUT = ROOT / "datasets" / "_staging" / "v7_object_annotation_staging_v1"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_object_annotation_staging_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def link_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("annotation staging already exists; refusing to overwrite")
    image_dir = OUTPUT / "images"
    image_dir.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    rows: list[dict[str, str]] = []
    with CURRENT_REPORT.open(encoding="utf-8-sig", newline="") as handle:
        for source_row in csv.DictReader(handle):
            class_id = "1" if source_row["routing_class"] == "passive_like_staged_victim_candidate" else "2"
            rows.append(
                {
                    "audit_scope": "combined_v7_curated_candidate_audit_v5",
                    "audit_candidate_index": source_row["candidate_index"],
                    "source_image": source_row["image"],
                    "source_id": source_row["source_id"],
                    "production_group": source_row["production_group"],
                    "page_url": source_row["page_url"],
                    "source_detail": source_row["source_detail"],
                    "routing_class_id": class_id,
                    "routing_class_name": "passive_drowning" if class_id == "1" else "swimming",
                    "source_sha256": source_row["sha256"].upper(),
                }
            )

    with LEGACY_REPORT.open(encoding="utf-8-sig", newline="") as handle:
        for source_row in csv.DictReader(handle):
            class_id = "1" if source_row["routing_class_name"] == "passive_drowning" else "2"
            rows.append(
                {
                    "audit_scope": "dvids_v7_candidate_pool_legacy_diverse",
                    "audit_candidate_index": source_row["candidate_index"],
                    "source_image": (LEGACY_POOL / source_row["image"]).relative_to(ROOT).as_posix(),
                    "source_id": source_row["source_stem"],
                    "production_group": source_row["production_group"],
                    "page_url": source_row["page_url"],
                    "source_detail": f'{source_row["source_stem"]}@{source_row["timestamp_s"]}s',
                    "routing_class_id": class_id,
                    "routing_class_name": "passive_drowning" if class_id == "1" else "swimming",
                    "source_sha256": source_row["sha256"].upper(),
                }
            )

    physical_sha256: set[str] = set()
    for index, row in enumerate(rows):
        source = ROOT / row["source_image"]
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = sha256(source)
        if actual != row["source_sha256"]:
            raise ValueError(f"SHA-256 mismatch: {source}")
        if actual in physical_sha256:
            raise ValueError(f"cross-scope exact duplicate survived audit: {source}")
        physical_sha256.add(actual)
        suffix = source.suffix.lower() if source.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
        staged_name = f"v7ann_{index:05d}_{row['source_id']}_{row['routing_class_name']}{suffix}"
        staged = image_dir / staged_name
        row["staged_image"] = staged.relative_to(ROOT).as_posix()
        row["staging_method"] = link_or_copy(source, staged)
        row["annotation_status"] = "awaiting_object_proposals"

    fields = list(rows[0])
    with (REPORT / "staging_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    counts = {
        "status": "annotation_staging_only_not_trainable",
        "physical_images": len(rows),
        "routing_counts": {
            "passive_drowning": sum(row["routing_class_name"] == "passive_drowning" for row in rows),
            "swimming": sum(row["routing_class_name"] == "swimming" for row in rows),
        },
        "production_groups": {
            name: len({row["production_group"] for row in rows if row["routing_class_name"] == name})
            for name in ("passive_drowning", "swimming")
        },
        "exact_sha256_duplicates": len(rows) - len(physical_sha256),
        "next_required_step": "two-model object proposal inference and overlay QA",
    }
    (REPORT / "summary.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
