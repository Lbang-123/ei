#!/usr/bin/env python3
"""Freeze visual review decisions for DVIDS rescue-gallery round 3."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round3"
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round3_curated"

DECISIONS: dict[int, tuple[str, str]] = {
    8220772: ("passive_like_staged_victim_candidate", "explicit unconscious-victim drill; clear face-down victim in open water"),
    8220774: ("passive_like_staged_victim_candidate", "explicit unconscious-victim drill; supported limp-looking body on rescue craft"),
    8220779: ("passive_like_staged_victim_candidate", "explicit unconscious-victim drill; visible supported body being recovered"),
    8220784: ("passive_like_staged_victim_candidate", "explicit unconscious-victim drill; victim supported face-up on rescue sled"),
    8220786: ("passive_like_staged_victim_candidate", "explicit unconscious-victim drill; clear supported limp-looking victim"),

    8220776: ("ambiguous_rescue_context_excluded", "caption is explicit but victim is mostly obscured during loading"),
    8220778: ("ambiguous_rescue_context_excluded", "only a very small head is visible beside the craft"),
    8220780: ("ambiguous_rescue_context_excluded", "only head/helmet is visible at the waterline"),
    8220782: ("ambiguous_rescue_context_excluded", "caption says unconscious but visible posture appears active"),

    8220771: ("water_activity_hard_negative", "active single-person rescue/craft interaction"),
    8220773: ("water_activity_hard_negative", "active single-person rescue/craft interaction"),
    8220775: ("water_activity_hard_negative", "distant active watercraft training"),
    8220777: ("water_activity_hard_negative", "watercraft operation without visible victim"),
    8220781: ("water_activity_hard_negative", "multiple active watercraft maneuvers"),
    8220783: ("water_activity_hard_negative", "watercraft/rescuer activity without passive victim"),
    8220785: ("water_activity_hard_negative", "clearly active waving trainee"),
    8220787: ("water_activity_hard_negative", "watercraft/rescuer activity with no visible passive victim"),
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
        raise FileExistsError("round-3 curation outputs already exist; refusing to overwrite")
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
            "production_group": "MCBH_iWaterman_MRV_2024" if eligible else "excluded_not_counted_as_positive_source",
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
        "passive_like_independent_production_groups": 1,
        "passive_like_production_groups": ["MCBH_iWaterman_MRV_2024"],
        "source_rights_marking": "PUBLIC DOMAIN on archived DVIDS item pages",
        "rights_notice_url": "https://www.dvidshub.net/about/copyright",
        "automatic_labeling": False,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
