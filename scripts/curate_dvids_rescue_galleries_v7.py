#!/usr/bin/env python3
"""Freeze the human visual review of the DVIDS rescue still-image pool.

The output is a routing/curation artifact, not object-level ground truth.  It
keeps ambiguous rescue context out of the train-eligible pool and records
independent productions so multiple photos from one exercise are not counted
as independent sources.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7"
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_curated"


# These decisions were made from full-resolution review sheets plus the DVIDS
# title/caption.  "Passive-like" describes visible pose only; it does not claim
# that a real drowning occurred (all are staged rescue/training contexts).
DECISIONS: dict[int, tuple[str, str]] = {
    2723951: ("passive_like_staged_victim_candidate", "clear face-up fully supported limp-looking victim"),
    451014: ("passive_like_staged_victim_candidate", "face-up victim on in-water spine board; staged spinal-rescue context"),
    451015: ("passive_like_staged_victim_candidate", "clear supported face-up victim; staged spinal-rescue context"),
    451016: ("passive_like_staged_victim_candidate", "clear supported face-up victim; same staged spinal-rescue event"),
    5254422: ("passive_like_staged_victim_candidate", "clear shallow-water passive victim supported by rescuer"),
    5748531: ("passive_like_staged_victim_candidate", "clear recovered unresponsive-victim pose supported in water"),
    5748533: ("passive_like_staged_victim_candidate", "victim secured on rescue board; partially obscured but usable"),

    2723940: ("ambiguous_rescue_context_excluded", "caption says bottom rescue but visible behavior is ambiguous"),
    3277134: ("ambiguous_rescue_context_excluded", "surf rescue victim is largely obscured"),
    3277142: ("ambiguous_rescue_context_excluded", "stretcher/land extraction rather than in-water passive behavior"),
    451009: ("ambiguous_rescue_context_excluded", "waiting victim on deck; no drowning-like water pose"),
    451010: ("ambiguous_rescue_context_excluded", "active rear-head-hold escape setup"),
    451011: ("ambiguous_rescue_context_excluded", "active attack/escape drill"),
    5254423: ("ambiguous_rescue_context_excluded", "deep-water board extraction; victim mostly hidden"),
    5254428: ("ambiguous_rescue_context_excluded", "visual-caption mismatch prevents high-confidence routing"),
    572430: ("ambiguous_rescue_context_excluded", "backboard extraction is small and visually ambiguous"),
    5748525: ("ambiguous_rescue_context_excluded", "caption is explicit but victim is only a distant underwater silhouette"),
    896859: ("ambiguous_rescue_context_excluded", "instruction/extraction context without clear passive pose"),
    896860: ("ambiguous_rescue_context_excluded", "role-playing victim appears active"),

    2723930: ("water_activity_hard_negative", "normal surface swimming"),
    2723933: ("water_activity_hard_negative", "normal surface swimming"),
    2723934: ("water_activity_hard_negative", "normal surface swimming"),
    2723952: ("water_activity_hard_negative", "active weighted treading"),
    451012: ("water_activity_hard_negative", "active treading-water drill"),
    451013: ("water_activity_hard_negative", "active treading-water drill"),
    451018: ("water_activity_hard_negative", "water polo activity"),
    451019: ("water_activity_hard_negative", "distance swim activity"),
    5254424: ("water_activity_hard_negative", "rescue entry without visible passive victim"),
    5254426: ("water_activity_hard_negative", "in-water rescue activity without target victim"),
    896858: ("water_activity_hard_negative", "active dive entry"),

    2723935: ("rejected_not_human_target", "CPR dummy/mannequin"),
    2723936: ("rejected_not_human_target", "CPR dummy/mannequin"),
    2723939: ("rejected_not_human_target", "CPR dummy/mannequin"),
    3277137: ("rejected_irrelevant", "equipment/rope scene"),
    3277143: ("rejected_irrelevant", "equipment/rope scene"),
    3277145: ("rejected_irrelevant", "equipment/rope scene"),
    3277148: ("rejected_irrelevant", "equipment/rope scene"),
    572368: ("rejected_irrelevant", "unrelated recommendation image"),
    572431: ("rejected_irrelevant", "unrelated recommendation image"),
    572432: ("rejected_irrelevant", "unrelated recommendation image"),
    572433: ("rejected_irrelevant", "unrelated recommendation image"),
    5748538: ("rejected_not_human_target", "CPR mannequin"),
}


PRODUCTION_GROUPS = {
    2723951: "Ramstein_WaterSurvival_2016",
    451014: "CherryPoint_AdvancedWaterSurvival_2011",
    451015: "CherryPoint_AdvancedWaterSurvival_2011",
    451016: "CherryPoint_AdvancedWaterSurvival_2011",
    5254422: "CampLejeune_LifeguardTraining_2019",
    5748531: "Barstow_LifeguardTraining_2019",
    5748533: "Barstow_LifeguardTraining_2019",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    manifest = REPORT / "source_manifest.csv"
    decisions_path = REPORT / "review_decisions.csv"
    summary_path = REPORT / "curation_summary.json"
    if decisions_path.exists() or summary_path.exists() or OUTPUT.exists():
        raise FileExistsError("curation outputs already exist; refusing to overwrite")

    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    found = {int(row["photo_id"]) for row in rows}
    if found != set(DECISIONS):
        raise ValueError(f"decision coverage mismatch: missing={sorted(found-set(DECISIONS))}, extra={sorted(set(DECISIONS)-found)}")

    output_rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for row in rows:
        photo_id = int(row["photo_id"])
        routing_class, rationale = DECISIONS[photo_id]
        counts[routing_class] = counts.get(routing_class, 0) + 1
        source_image = ROOT / row["local_image"]
        if sha256(source_image) != row["sha256"].upper():
            raise ValueError(f"source hash mismatch: {source_image}")
        eligible = routing_class in {
            "passive_like_staged_victim_candidate",
            "water_activity_hard_negative",
        }
        local_curated = ""
        if eligible:
            destination = OUTPUT / routing_class / source_image.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, destination)
            local_curated = destination.relative_to(ROOT).as_posix()
        output_rows.append({
            **row,
            "review_routing_class": routing_class,
            "review_rationale": rationale,
            "train_eligible_after_review": str(eligible).lower(),
            "production_group": PRODUCTION_GROUPS.get(photo_id, "excluded_or_hard_negative_not_counted_as_positive_source"),
            "local_curated_image": local_curated,
            "review_label_status": "image_level_routing_only_not_object_ground_truth",
        })

    with decisions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    positive_groups = {
        PRODUCTION_GROUPS[int(row["photo_id"])]
        for row in output_rows
        if row["review_routing_class"] == "passive_like_staged_victim_candidate"
    }
    summary = {
        "status": "reviewed_staging_candidates_not_merged_not_object_ground_truth",
        "reviewed_images": len(output_rows),
        "routing_counts": counts,
        "train_eligible_images": sum(row["train_eligible_after_review"] == "true" for row in output_rows),
        "passive_like_physical_images": counts.get("passive_like_staged_victim_candidate", 0),
        "passive_like_independent_production_groups": len(positive_groups),
        "passive_like_production_groups": sorted(positive_groups),
        "source_rights_marking": "PUBLIC DOMAIN on archived DVIDS item pages",
        "rights_notice_url": "https://www.dvidshub.net/about/copyright",
        "automatic_labeling": False,
        "counting_rule": "photos from one exercise are one production group; physical images are not independent sources",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
