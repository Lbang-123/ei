#!/usr/bin/env python3
"""Apply archived semantic-review decisions to the v1 holdout candidates."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "datasets" / "drowning_locked_confirmatory_v1_candidates"
V2 = ROOT / "datasets" / "drowning_locked_confirmatory_v2_candidates"
REPORT = ROOT / "reports" / "locked_confirmatory_v2"
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


def decide(row: dict[str, str]) -> tuple[str, int | None, str]:
    stem = row["source_stem"]
    frame = int(row["source_frame_index"])
    original_class = int(row["intended_class_id"])

    if stem == "DOD_100772891" and original_class == 0 and frame <= 200:
        return "reject", None, "rescue-tube drill; no unambiguous active-drowning target"
    if stem == "DOD_100772891" and original_class == 0 and frame >= 1199:
        return "keep_reclassify", 2, "visual review shows unassisted underwater swimming"
    if stem == "DOD_102364272" and 1259 <= frame <= 1424:
        return "reject", None, "victim state is obscured/ambiguous during rescue setup"
    return "keep", original_class, "intended behavior is visible and consistent with source context"


def main() -> int:
    if V2.exists() or REPORT.exists():
        raise FileExistsError("v2 output already exists; do not overwrite archived curation")
    image_dir = V2 / "images" / "test"
    image_dir.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    with (V1 / "candidate_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    kept_rows: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []
    class_counts = {class_id: 0 for class_id in CLASS_NAMES}
    source_counts: dict[str, int] = {}

    for row in rows:
        action, final_class, reason = decide(row)
        decision = {
            "image": row["image"],
            "source_stem": row["source_stem"],
            "source_frame_index": row["source_frame_index"],
            "timestamp_s": row["timestamp_s"],
            "original_intended_class": row["intended_class_name"],
            "decision": action,
            "final_routing_class": CLASS_NAMES[final_class] if final_class is not None else "",
            "reason": reason,
            "review_status": "first_pass_visual_semantic_review",
        }
        decisions.append(decision)
        if final_class is None:
            continue

        source_image = V1 / row["image"]
        output_name = (
            f'{row["source_stem"]}_{int(row["source_frame_index"]):07d}_'
            f"{CLASS_NAMES[final_class]}.jpg"
        )
        output_image = image_dir / output_name
        os.link(source_image, output_image)
        kept = dict(row)
        kept.update(
            {
                "image": output_image.relative_to(V2).as_posix(),
                "intended_class_id": final_class,
                "intended_class_name": CLASS_NAMES[final_class],
                "annotation_status": "curated_candidate_not_ground_truth",
                "v1_semantic_decision": action,
                "v1_semantic_reason": reason,
            }
        )
        kept_rows.append(kept)
        class_counts[final_class] += 1
        source_counts[row["source_stem"]] = source_counts.get(row["source_stem"], 0) + 1

    with (V2 / "candidate_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kept_rows[0]))
        writer.writeheader()
        writer.writerows(kept_rows)
    with (REPORT / "semantic_curation_decisions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)

    summary = {
        "status": "curated_annotation_candidates_only",
        "v1_frames": len(rows),
        "kept_frames": len(kept_rows),
        "rejected_frames": sum(row["decision"] == "reject" for row in decisions),
        "reclassified_frames": sum(
            row["decision"] == "keep_reclassify" for row in decisions
        ),
        "source_frame_counts": source_counts,
        "routing_class_frame_counts": {
            CLASS_NAMES[class_id]: count for class_id, count in class_counts.items()
        },
        "hardlink_note": "v2 files are storage aliases of v1 source frames and are counted once as physical source frames",
        "ground_truth_status": "not yet; bounding boxes and second-pass behavior review remain required",
    }
    (REPORT / "curation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
