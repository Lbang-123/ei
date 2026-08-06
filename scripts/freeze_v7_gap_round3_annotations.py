"""Materialize visually reviewed round-3 annotations and QA overlays.

The existing v6 detector is used only as a localization proposal source. Final
classes and proposal selection are fixed below from frame-by-frame visual
review; detector-predicted classes are not treated as ground truth.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_val_gap_round3_candidates"
SOURCE_MANIFEST = SOURCE_REPORT / "candidate_manifest.csv"
PROPOSAL_LABELS = SOURCE_REPORT / "v6_lowconf_proposals" / "labels"
OUTPUT = ROOT / "datasets" / "_staging" / "v7_gap_round3_frozen_v2"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_gap_round3_frozen_v2"

# Each tuple is (final class id, zero-based proposal-line index).  Proposal
# indices were selected after full-resolution visual inspection.
DECISIONS: dict[int, list[tuple[int, int]]] = {
    0: [(1, 0)],
    1: [(1, 0)],
    2: [(1, 0)],
    3: [(1, 0)],
    4: [(1, 0)],
    5: [(1, 0)],
    7: [(2, 1), (2, 2)],
    8: [(2, 2)],
    9: [(2, 2), (2, 4)],
    10: [(2, 3)],
    13: [(2, 1), (2, 6)],
    14: [(2, 0)],
    16: [(2, 1)],
    18: [(1, 0), (2, 1)],
    19: [(2, 0)],
    28: [(2, 1), (1, 2)],
    29: [(1, 1), (2, 2)],
}

REJECTIONS = {
    6: "severe_splash_no_reliably_bounded_subject",
    11: "foreground_observer_occlusion_and_incomplete_swimmer_coverage",
    12: "foreground_observer_occlusion_and_incomplete_swimmer_coverage",
    15: "instructional_overlay_and_no_passive_target_visible",
    17: "second_pass_reject_passive_target_too_severely_cropped_at_frame_edge",
    20: "instructional_overlay_and_passive_target_obscured",
    21: "instructional_overlay_and_passive_target_obscured",
    22: "cropped_overlapping_underwater_pair_not_reliably_separable",
    23: "overlapping_pair_not_reliably_separable",
    24: "instructional_overlay",
    25: "instructional_overlay",
    26: "instructional_overlay",
    27: "instructional_overlay",
}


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


def read_proposals(path: Path) -> list[tuple[int, float, float, float, float, float]]:
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f"Unexpected proposal line in {path}: {line}")
        values.append((int(parts[0]), *(float(value) for value in parts[1:])))
    return values


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Round-3 frozen annotation output exists; refusing to overwrite")
    if set(DECISIONS) & set(REJECTIONS):
        raise ValueError("Decision and rejection index overlap")
    if set(DECISIONS) | set(REJECTIONS) != set(range(30)):
        raise ValueError("Every extracted candidate must have an explicit decision")

    image_dir = OUTPUT / "images"
    label_dir = OUTPUT / "labels"
    overlay_dir = REPORT / "overlays"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    overlay_dir.mkdir(parents=True)

    with SOURCE_MANIFEST.open(encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    frozen_rows = []
    rejection_rows = []
    class_counts: Counter[int] = Counter()

    for source_row in source_rows:
        index = int(source_row["candidate_index"])
        if index in REJECTIONS:
            rejection_rows.append({**source_row, "rejection_reason": REJECTIONS[index]})
            continue
        source_image = ROOT / source_row["image"]
        proposal_path = PROPOSAL_LABELS / f"{source_image.stem}.txt"
        proposals = read_proposals(proposal_path)
        final_boxes = []
        audit_items = []
        for final_class, proposal_index in DECISIONS[index]:
            if proposal_index >= len(proposals):
                raise IndexError(f"Missing proposal {proposal_index} for candidate {index}")
            proposed_class, x, y, w, h, confidence = proposals[proposal_index]
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f"Out-of-bounds selected proposal for candidate {index}")
            final_boxes.append((final_class, x, y, w, h))
            class_counts[final_class] += 1
            audit_items.append(
                f"proposal_line={proposal_index};proposal_class={proposed_class};"
                f"proposal_conf={confidence:.6f};final_class={final_class}"
            )

        output_image = image_dir / source_image.name
        output_label = label_dir / f"{source_image.stem}.txt"
        materialization = link_or_copy(source_image, output_image)
        output_label.write_text(
            "".join(f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for cls, x, y, w, h in final_boxes),
            encoding="utf-8",
        )

        image = cv2.imread(str(source_image))
        if image is None:
            raise OSError(source_image)
        height, width = image.shape[:2]
        colors = {1: (0, 140, 255), 2: (255, 120, 20)}
        names = {1: "passive", 2: "swimming"}
        for cls, x, y, w, h in final_boxes:
            x1 = max(0, round((x - w / 2) * width))
            y1 = max(0, round((y - h / 2) * height))
            x2 = min(width - 1, round((x + w / 2) * width))
            y2 = min(height - 1, round((y + h / 2) * height))
            cv2.rectangle(image, (x1, y1), (x2, y2), colors[cls], 4)
            cv2.putText(image, names[cls], (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[cls], 2, cv2.LINE_AA)
        overlay = overlay_dir / source_image.name
        if not cv2.imwrite(str(overlay), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(overlay)

        frozen_rows.append(
            {
                **source_row,
                "frozen_image": output_image.relative_to(ROOT).as_posix(),
                "frozen_label": output_label.relative_to(ROOT).as_posix(),
                "frozen_image_sha256": sha256(output_image),
                "frozen_label_sha256": sha256(output_label),
                "materialization": materialization,
                "box_count": len(final_boxes),
                "passive_instances": sum(box[0] == 1 for box in final_boxes),
                "swimming_instances": sum(box[0] == 2 for box in final_boxes),
                "annotation_method": "v6_lowconf_localization_proposal_plus_full_resolution_visual_class_and_box_selection",
                "proposal_audit": "|".join(audit_items),
                "qa_overlay": overlay.relative_to(ROOT).as_posix(),
                "qa_status": "first_pass_complete_pending_second_overlay_pass",
                "training_status": "frozen_not_merged_not_trained",
            }
        )

    fields = list(frozen_rows[0])
    with (REPORT / "frozen_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frozen_rows)
    with (REPORT / "rejections.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rejection_rows[0]))
        writer.writeheader()
        writer.writerows(rejection_rows)
    summary = {
        "status": "FROZEN_PENDING_SECOND_PASS_OVERLAY_QA_AND_REFERENCE_COLLISION_AUDIT",
        "extracted_candidates": len(source_rows),
        "frozen_images": len(frozen_rows),
        "rejected_images": len(rejection_rows),
        "instances": {
            "passive_drowning": class_counts[1],
            "swimming": class_counts[2],
        },
        "production_groups": sorted({row["production_group"] for row in frozen_rows}),
        "exact_image_duplicates": len(frozen_rows) - len({row["frozen_image_sha256"] for row in frozen_rows}),
        "next_required_gate": "second_pass_overlay_qa_then_v6_locked_exact_near_collision_audit",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
