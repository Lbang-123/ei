#!/usr/bin/env python3
"""Freeze visual review decisions for DVIDS rescue-gallery round 2."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round2"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round2"
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round2_curated"

DECISIONS: dict[int, tuple[str, str]] = {
    6125519: ("passive_like_staged_victim_candidate", "clearly supported, horizontal limp-looking underwater victim"),
    8041603: ("passive_like_staged_victim_candidate", "simulated victim face-up and fully towed behind rescue board"),
    8041605: ("passive_like_staged_victim_candidate", "clear face-up simulated victim supported during water-edge extraction"),

    6125518: ("ambiguous_rescue_context_excluded", "underwater carry but victim is visibly participating in the drill"),
    6125520: ("ambiguous_rescue_context_excluded", "supported rescue pose with raised/active arm"),
    6125524: ("ambiguous_rescue_context_excluded", "active hold/escape drill rather than passive victim"),
    6125525: ("ambiguous_rescue_context_excluded", "rescue context but victim limbs appear active"),
    8041604: ("ambiguous_rescue_context_excluded", "victim is small and heavily occluded by rescuers/flotation equipment"),

    6125517: ("water_activity_hard_negative", "active underwater equipment placement"),
    6125521: ("water_activity_hard_negative", "active underwater uniform/equipment task"),

    6125523: ("rejected_irrelevant", "land-based stretching with no water behavior"),
    8041601: ("rejected_irrelevant", "responders walking on shore with rescue board"),
}

PRODUCTION_GROUPS = {
    6125519: "ParrisIsland_MCIWS_2020_Photo",
    8041603: "Yokosuka_WaterRescue_2023",
    8041605: "Yokosuka_WaterRescue_2023",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    decisions_path = REPORT / "review_decisions.csv"
    summary_path = REPORT / "curation_summary.json"
    if decisions_path.exists() or summary_path.exists() or OUTPUT.exists():
        raise FileExistsError("round-2 curation outputs already exist; refusing to overwrite")
    with (REPORT / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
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
        eligible = routing_class in {"passive_like_staged_victim_candidate", "water_activity_hard_negative"}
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
        for row in output_rows if row["review_routing_class"] == "passive_like_staged_victim_candidate"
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
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
