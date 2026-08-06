#!/usr/bin/env python3
"""Freeze conservative visual-review decisions for DVIDS gallery round 4."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round4"
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round4_curated"

# A positive requires a visible person in water with a clearly supported, limp,
# face-down, or otherwise passive-looking posture. Caption text alone is not enough.
PASSIVE_LIKE = {
    5554351, 5554352, 5554353, 5554367, 5554370, 5554373,
    5554379, 5554382, 5554389, 5554392, 5554396, 5554398,
    5554551, 5554554, 5560986, 5561016,
    8371106,
    9140266, 9140271, 9140280, 9140293, 9140295, 9140298, 9140302,
}

HARD_NEGATIVE = {
    5554359, 5554594, 5554604, 5554615, 5554617, 5560930, 5560995,
    8371091, 8371094, 8371108, 8371110, 8371111, 8371112, 8371113,
    8438058,
    8882804, 8882805, 8882807, 8882808, 8882809, 8882811,
    8882812, 8882813, 8882814, 8882816, 8882817, 8882818,
    9140261, 9140276, 9140283, 9140287, 9140289, 9140290, 9140301,
}

AMBIGUOUS_RESCUE = {
    5554364, 5560990, 5561006, 5561009,
    8371103, 8371105,
    8438061, 8438066,
}

MANNEQUIN_OR_EMPTY_SCENE = {
    8438062, 8438063, 8438064, 8438065,
    8882810, 8882815,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def production_group(photo_id: int) -> str:
    if 5_554_000 <= photo_id < 5_562_000:
        return "USU_Dive_Medicine_Rescue_2019"
    if 8_371_000 <= photo_id < 8_372_000:
        return "Camp_Schwab_Watercraft_Rescue_2024"
    if 8_438_000 <= photo_id < 8_439_000:
        return "Onslow_Beach_Emergency_Response_2024"
    if 8_882_000 <= photo_id < 8_883_000:
        return "FDCC_Djibouti_Swim_Assessment_2025"
    if 9_140_000 <= photo_id < 9_141_000:
        return "MCWSS_Combat_Center_2025"
    raise ValueError(f"unmapped production group: {photo_id}")


def decision(photo_id: int) -> tuple[str, str]:
    if photo_id in PASSIVE_LIKE:
        return (
            "passive_like_staged_victim_candidate",
            "captioned rescue/casualty drill and visual review confirms a visible in-water supported or passive-looking victim",
        )
    if photo_id in HARD_NEGATIVE:
        return (
            "water_activity_hard_negative",
            "visual review shows active swimming, rescue approach, watercraft, or survival activity without a clear passive-looking victim",
        )
    if photo_id in AMBIGUOUS_RESCUE:
        return (
            "ambiguous_rescue_context_excluded",
            "rescue context is present but the victim is obscured, out of water, responsive, or otherwise unsuitable for a passive label",
        )
    if photo_id in MANNEQUIN_OR_EMPTY_SCENE:
        return (
            "mannequin_or_empty_scene_excluded",
            "scene contains a mannequin/empty pool or no real visible in-water person suitable for behavioral training",
        )
    return (
        "irrelevant_nonbehavioral_excluded",
        "visual review found no qualifying passive-in-water subject or useful active-water hard negative",
    )


def main() -> int:
    decisions_path = REPORT / "review_decisions.csv"
    summary_path = REPORT / "curation_summary.json"
    if decisions_path.exists() or summary_path.exists() or OUTPUT.exists():
        raise FileExistsError("round-4 curation outputs already exist; refusing to overwrite")
    with (REPORT / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    found = {int(row["photo_id"]) for row in rows}
    named_sets = [PASSIVE_LIKE, HARD_NEGATIVE, AMBIGUOUS_RESCUE, MANNEQUIN_OR_EMPTY_SCENE]
    if any(left & right for i, left in enumerate(named_sets) for right in named_sets[i + 1 :]):
        raise ValueError("review decision sets overlap")
    explicitly_named = set().union(*named_sets)
    if not explicitly_named <= found:
        raise ValueError(f"unknown decision ids: {sorted(explicitly_named - found)}")

    output_rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    eligible_groups: dict[str, set[str]] = {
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
        "reviewed_images": len(output_rows),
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
        "positive_acceptance_rule": "visible real person in water with supported/limp/face-down/passive-looking posture; caption alone is insufficient",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
