"""Record conservative visual decisions for medium-scale passive candidates.

The decisions are advisory and do not rewrite labels or dataset splits.  Only
frames with clear motionless/horizontal victim or rescue context are retained
as high-confidence passive candidates.  Clearly active/normal-water behavior is
flagged for exclusion, while static ambiguity is quarantined rather than
relabelled.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "drowning_v8_medium_passive_semantic_review_v1"
INPUT = REPORT / "review_manifest.csv"

RETAIN = {
    1, 3, 9, 10, 19, 20, 21, 22, 23, 24, 25, 26, 50, 53, 54, 55,
    56, 57, 58, 67, 69, 70, 71, 72, 73, 76, 77, 78, 79, 80, 81, 82,
}
EXCLUDE_NONPASSIVE = {
    4, 16, 17, 18, 27, 29, 30, 31, 34, 35, 36, 37, 38, 39, 40, 41,
    51, 52, 59, 60, 61, 62, 64, 65, 68, 74,
}
QUARANTINE = {
    2, 5, 6, 7, 8, 11, 12, 13, 14, 15, 28, 32, 33, 42, 43, 44,
    45, 46, 47, 48, 49, 63, 66, 75,
}


def decision_note(index: int, decision: str) -> str:
    if decision == "retain_passive_high_confidence":
        if 19 <= index <= 25 or 53 <= index <= 58:
            return "supine motionless-victim sequence with consistent pool/rescue context"
        if 76 <= index <= 82:
            return "horizontal victim sequence with lifeguard/rescuer context"
        if index in {3, 50, 67, 71, 73}:
            return "horizontal or face-up victim with explicit nearby rescue context"
        if index in {69, 70, 72}:
            return "motionless horizontal/underwater posture with no visible propulsion cue"
        return "clear passive horizontal/motionless posture supported by scene context"
    if decision == "exclude_visible_nonpassive_behavior":
        if 37 <= index <= 41 or index in {4, 29, 30, 31, 35, 36, 59, 60, 61, 62, 64, 65}:
            return "visible upright, splashing, raised-arm, struggling, or self-propelled behavior"
        if index in {16, 17, 18, 27, 34, 51, 52, 68, 74}:
            return "normal swimming/diving/treading or explicit self-rescue activity"
        return "visible nonpassive water activity"
    if index == 28:
        return "target is not sufficiently visible inside the annotated box"
    if index in {12, 13, 14, 15, 42, 43, 44, 45, 46, 47, 48, 49, 66}:
        return "underwater crouched/sunk posture is static-frame ambiguous without reliable temporal evidence"
    return "single-frame pose, occlusion, low quality, or context is insufficient for a reliable behavior label"


def main() -> None:
    output = REPORT / "reviewed_manifest.csv"
    summary_path = REPORT / "reviewed_summary.json"
    if output.exists() or summary_path.exists():
        raise FileExistsError("Refusing to overwrite completed semantic review")
    if RETAIN & EXCLUDE_NONPASSIVE or RETAIN & QUARANTINE or EXCLUDE_NONPASSIVE & QUARANTINE:
        raise RuntimeError("Decision sets overlap")
    if RETAIN | EXCLUDE_NONPASSIVE | QUARANTINE != set(range(1, 83)):
        raise RuntimeError("Decision sets do not cover exactly review indices 1--82")

    rows = list(csv.DictReader(INPUT.open(encoding="utf-8-sig")))
    if len(rows) != 82:
        raise RuntimeError(f"Expected 82 canonical rows, observed {len(rows)}")
    decision_counts: Counter[str] = Counter()
    physical_counts: Counter[str] = Counter()
    event_decisions: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        index = int(row["review_index"])
        if index in RETAIN:
            decision = "retain_passive_high_confidence"
            confidence = "high"
            eligible = "True"
        elif index in EXCLUDE_NONPASSIVE:
            decision = "exclude_visible_nonpassive_behavior"
            confidence = "high"
            eligible = "False"
        else:
            decision = "quarantine_ambiguous"
            confidence = "insufficient_for_behavior_label"
            eligible = "False"
        row["semantic_decision"] = decision
        row["semantic_confidence"] = confidence
        row["review_note"] = decision_note(index, decision)
        row["eligible_for_clean_train"] = eligible
        variants = int(row["augmentation_variants"])
        decision_counts[decision] += 1
        physical_counts[decision] += variants
        event_decisions[row["approximate_event_key"]][decision] += 1

    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "MEDIUM_PASSIVE_SEMANTIC_REVIEW_COMPLETE_DECISIONS_NOT_APPLIED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_frames_reviewed": len(rows),
        "source_physical_instances_represented": sum(
            int(row["augmentation_variants"]) for row in rows
        ),
        "canonical_decision_counts": dict(sorted(decision_counts.items())),
        "physical_variant_decision_counts": dict(sorted(physical_counts.items())),
        "high_confidence_passive_share_canonical": decision_counts[
            "retain_passive_high_confidence"
        ] / len(rows),
        "review_method": "visual review of annotated canonical frames; rescue/sequence context used when visible; ambiguous single frames quarantined",
        "important_limit": "decisions are conservative audit recommendations and have not changed any source label or training view",
        "events_with_retained_passive_candidates": sum(
            counts["retain_passive_high_confidence"] > 0
            for counts in event_decisions.values()
        ),
        "approximate_event_key_is_heuristic": True,
        "training_data_modified": False,
        "protected_splits_accessed": False,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
