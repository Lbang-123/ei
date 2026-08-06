#!/usr/bin/env python3
"""Freeze conservative visual-review decisions for DVIDS gallery round 5."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round5"
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round5_curated"

# Positive routing requires the image itself to show an in-water victim in a
# supported, supine, or clearly passive-looking posture.  Rescue captions alone
# do not qualify a frame.
PASSIVE_LIKE = {9137058, 9137059, 9137060, 9137061}

HARD_NEGATIVE = {
    9494777, 9494780, 9494786, 9494797, 9494799, 9494801, 9494806,
    9494813, 9494814, 9494817, 9494819,
    9496382, 9496384, 9496386, 9496388, 9496390, 9496391, 9496393,
    9496397, 9496399, 9496403, 9496414, 9496415, 9496417, 9496419,
    9496421, 9496423, 9496425, 9496426,
}

AMBIGUOUS_RESCUE = {
    9494795, 9494798, 9494800, 9494821, 9494822, 9494823,
    9494824, 9494826, 9494827, 9496401, 9496430, 9496431,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def production_group(photo_id: int) -> str:
    if 9_137_000 <= photo_id < 9_138_000:
        # Same course/event as round 4, but a second photographer.  It must not
        # be claimed as a new independent production.
        return "MCWSS_Combat_Center_2025"
    if 9_494_000 <= photo_id < 9_495_000:
        return "Quantico_WSA_2026_Day2_Melendez"
    if 9_496_000 <= photo_id < 9_497_000:
        return "Quantico_WSA_2026_Day1_Gurule"
    raise ValueError(f"unmapped production group: {photo_id}")


def decision(photo_id: int) -> tuple[str, str]:
    if photo_id in PASSIVE_LIKE:
        return (
            "passive_like_staged_victim_candidate",
            "captioned simulated drowning-victim drill and visual review confirms a visible supported/supine victim",
        )
    if photo_id in HARD_NEGATIVE:
        return (
            "water_activity_hard_negative",
            "visual review shows active swimming, survival floating, supervision, or a rescue lookalike without a passive victim",
        )
    if photo_id in AMBIGUOUS_RESCUE:
        return (
            "ambiguous_rescue_context_excluded",
            "rescue context is present but the visible participant is active/struggling or victim posture is obscured",
        )
    return (
        "irrelevant_nonbehavioral_excluded",
        "visual review found no qualifying in-water passive subject or useful water-activity hard negative",
    )


def main() -> int:
    decisions_path = REPORT / "review_decisions.csv"
    summary_path = REPORT / "curation_summary.json"
    if decisions_path.exists() or summary_path.exists() or OUTPUT.exists():
        raise FileExistsError("round-5 curation outputs already exist; refusing to overwrite")
    with (REPORT / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    rows_by_id: dict[int, dict[str, str]] = {}
    rediscovered: list[int] = []
    for row in raw_rows:
        photo_id = int(row["photo_id"])
        if photo_id in rows_by_id:
            if row["sha256"].upper() != rows_by_id[photo_id]["sha256"].upper():
                raise ValueError(f"same DVIDS photo id has conflicting hashes: {photo_id}")
            rediscovered.append(photo_id)
            continue
        rows_by_id[photo_id] = row
    rows = [rows_by_id[key] for key in sorted(rows_by_id)]
    found = set(rows_by_id)
    named_sets = [PASSIVE_LIKE, HARD_NEGATIVE, AMBIGUOUS_RESCUE]
    if any(left & right for i, left in enumerate(named_sets) for right in named_sets[i + 1 :]):
        raise ValueError("review decision sets overlap")
    explicitly_named = set().union(*named_sets)
    if not explicitly_named <= found:
        raise ValueError(f"unknown decision ids: {sorted(explicitly_named - found)}")

    output_rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    eligible_groups = {
        "passive_like_staged_victim_candidate": set(),
        "water_activity_hard_negative": set(),
    }
    for row in rows:
        photo_id = int(row["photo_id"])
        routing_class, rationale = decision(photo_id)
        counts[routing_class] = counts.get(routing_class, 0) + 1
        source_image = ROOT / row["local_image"]
        if sha256(source_image) != row["sha256"].upper():
            raise ValueError(f"source hash mismatch: {source_image}")
        eligible = routing_class in eligible_groups
        group = production_group(photo_id)
        local_curated = ""
        if eligible:
            destination = OUTPUT / routing_class / source_image.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, destination)
            local_curated = destination.relative_to(ROOT).as_posix()
            eligible_groups[routing_class].add(group)
        output_rows.append({
            **row,
            "review_routing_class": routing_class,
            "review_rationale": rationale,
            "train_eligible_after_review": str(eligible).lower(),
            "production_group": group,
            "local_curated_image": local_curated,
            "review_label_status": "image_level_routing_only_not_object_ground_truth",
        })
    with decisions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    summary = {
        "status": "reviewed_staging_candidates_not_merged_not_object_ground_truth",
        "raw_manifest_rows": len(raw_rows),
        "duplicate_seed_rediscoveries_excluded": len(rediscovered),
        "rediscovered_photo_ids": sorted(rediscovered),
        "reviewed_unique_images": len(output_rows),
        "routing_counts": counts,
        "train_eligible_images": sum(row["train_eligible_after_review"] == "true" for row in output_rows),
        "passive_like_physical_images": counts.get("passive_like_staged_victim_candidate", 0),
        "hard_negative_physical_images": counts.get("water_activity_hard_negative", 0),
        "passive_like_independent_production_groups": len(eligible_groups["passive_like_staged_victim_candidate"]),
        "passive_like_production_groups": sorted(eligible_groups["passive_like_staged_victim_candidate"]),
        "hard_negative_production_groups": sorted(eligible_groups["water_activity_hard_negative"]),
        "source_rights_marking": "PUBLIC DOMAIN on archived DVIDS item pages",
        "rights_notice_url": "https://www.dvidshub.net/about/copyright",
        "automatic_labeling": False,
        "positive_acceptance_rule": "visible real person in water with supported/supine/passive-looking posture; caption alone is insufficient",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
