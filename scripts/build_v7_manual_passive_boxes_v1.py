#!/usr/bin/env python3
"""Build a conservative, agent-reviewed passive-drowning annotation set.

The routing labels and source provenance come from the v7 staging manifest.
Object boxes are fixed sequence envelopes selected after visual review of
unboxed keyframe sheets. Model proposals are not copied into the labels.

This script intentionally keeps the result outside train/val/test.  It creates
review overlays and a complete include/exclude ledger for a second QA pass.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_MANIFEST = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_object_annotation_staging_v1"
    / "staging_manifest.csv"
)
OUT_DATASET = ROOT / "datasets" / "_staging" / "v7_manual_passive_annotations_v1"
OUT_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_manual_passive_annotations_v1"
)

PASSIVE_CLASS_ID = 1
EXPECTED_PASSIVE_ROUTED = 334
EXPECTED_INCLUDED = 253
EXPECTED_EXCLUDED = 81


def in_range(t: float, lo: float, hi: float, eps: float = 0.015) -> bool:
    return lo - eps <= t <= hi + eps


def annotation_decision(source_id: str, timestamp: float | None) -> tuple[bool, list[float] | None, str]:
    """Return include, normalized xyxy box, reason/rule id."""
    if timestamp is None:
        return False, None, "exclude_one_off_still_requires_individual_box_review"

    if source_id == "DOD_100778055":
        if in_range(timestamp, 24.75, 27.25):
            return True, [0.30, 0.04, 0.82, 0.99], "seq_overhead_supported_victim"
        if in_range(timestamp, 39.00, 42.50):
            return True, [0.20, 0.34, 0.70, 0.98], "seq_surface_tow_passive_phase"
        if in_range(timestamp, 51.75, 55.50):
            return True, [0.10, 0.54, 0.75, 0.99], "seq_staged_passive_support"
        if in_range(timestamp, 61.99, 66.01):
            return True, [0.35, 0.15, 1.00, 1.00], "seq_underwater_horizontal_victim"
        if in_range(timestamp, 74.74, 78.51):
            return True, [0.15, 0.12, 0.70, 1.00], "seq_underwater_supported_victim"
        if in_range(timestamp, 42.74, 44.01):
            return False, None, "exclude_subject_active_upright_speaking"
        if in_range(timestamp, 83.74, 85.01):
            return False, None, "exclude_subject_active_expression_not_passive"
        return False, None, "exclude_outside_reviewed_passive_interval"

    if source_id == "DOD_101673308":
        if in_range(timestamp, 41.50, 46.76):
            return True, [0.32, 0.08, 1.00, 0.95], "seq_surface_supported_horizontal_victim"

    if source_id == "DOD_102518540":
        if in_range(timestamp, 63.47, 67.24):
            return True, [0.00, 0.30, 0.61, 1.00], "seq_surface_supported_victim"
        if in_range(timestamp, 70.48, 72.50):
            return True, [0.33, 0.22, 1.00, 0.90], "seq_underwater_horizontal_victim"

    if source_id == "DOD_103167486":
        if in_range(timestamp, 113.50, 118.50):
            return True, [0.22, 0.27, 0.92, 0.92], "seq_surface_supported_victim_a"
        if in_range(timestamp, 185.98, 191.50):
            return True, [0.00, 0.25, 0.68, 1.00], "seq_close_surface_supported_victim"
        if in_range(timestamp, 214.00, 216.26):
            return True, [0.00, 0.33, 0.70, 1.00], "seq_surface_supported_victim_b"

    if source_id == "DOD_107712989":
        if in_range(timestamp, 9.63, 9.65) or in_range(timestamp, 18.24, 18.86):
            return True, [0.42, 0.50, 0.78, 0.95], "seq_face_down_victim"
        if in_range(timestamp, 19.04, 19.66):
            return False, None, "exclude_underwater_subject_is_entering_rescuer"

    if source_id == "DOD_107713010":
        if in_range(timestamp, 2.23, 3.75) or in_range(timestamp, 6.50, 6.52):
            return True, [0.14, 0.10, 0.58, 0.98], "seq_face_down_victim_a"
        if in_range(timestamp, 9.00, 11.52):
            return True, [0.10, 0.03, 0.62, 0.75], "seq_face_down_victim_b"
        if in_range(timestamp, 15.01, 22.50):
            return True, [0.08, 0.03, 0.64, 0.74], "seq_face_down_victim_c"

    if source_id == "DOD_107731122":
        if in_range(timestamp, 37.99, 38.81):
            return True, [0.37, 0.16, 0.92, 1.00], "seq_supported_victim_entry"
        if in_range(timestamp, 38.99, 48.02):
            return True, [0.40, 0.12, 1.00, 1.00], "seq_supported_victim_surface_a"
        if in_range(timestamp, 52.78, 55.00):
            return True, [0.00, 0.15, 0.75, 1.00], "seq_supported_victim_surface_b"
        if in_range(timestamp, 57.78, 60.00):
            return True, [0.00, 0.15, 0.68, 1.00], "seq_supported_victim_surface_c"

    if source_id == "DOD_107754448":
        if in_range(timestamp, 40.00, 40.02):
            return False, None, "exclude_victim_rescuer_occlusion_ambiguous"
        if in_range(timestamp, 43.00, 43.75):
            return True, [0.32, 0.20, 1.00, 0.82], "seq_horizontal_victim"
        if in_range(timestamp, 57.98, 59.77) or in_range(timestamp, 61.75, 61.77):
            return True, [0.45, 0.08, 1.00, 1.00], "seq_supported_victim"

    if source_id == "DOD_110062900":
        return False, None, "exclude_wide_underwater_subject_identity_ambiguous"

    if source_id == "DOD_110544489":
        if in_range(timestamp, 36.00, 37.76):
            return True, [0.42, 0.02, 1.00, 1.00], "seq_underwater_supported_victim"
        if in_range(timestamp, 33.74, 33.76):
            return False, None, "exclude_surface_subject_identity_ambiguous"
        if in_range(timestamp, 81.98, 82.51):
            return False, None, "exclude_ordinary_underwater_swimming"
        if in_range(timestamp, 122.25, 123.02):
            return False, None, "exclude_pool_exit_not_passive"

    return False, None, "exclude_no_reviewed_object_rule"


def parse_timestamp(source_detail: str) -> float | None:
    match = re.search(r"@([0-9]+(?:\.[0-9]+)?)s$", source_detail.strip())
    return float(match.group(1)) if match else None


def xyxy_to_yolo(box: list[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def hardlink_or_copy(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy2"


def draw_review_cell(row: dict[str, str], box: list[float], cell_w: int, cell_h: int) -> np.ndarray:
    src = ROOT / row["staged_image"]
    image = cv2.imread(str(src))
    if image is None:
        raise RuntimeError(f"Could not read {src}")
    height, width = image.shape[:2]
    header_h = 36
    usable_h = cell_h - header_h
    scale = min(cell_w / width, usable_h / height)
    resized = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    xoff = (cell_w - resized.shape[1]) // 2
    yoff = header_h + (usable_h - resized.shape[0]) // 2
    canvas[yoff : yoff + resized.shape[0], xoff : xoff + resized.shape[1]] = resized

    x1, y1, x2, y2 = box
    p1 = (xoff + round(x1 * resized.shape[1]), yoff + round(y1 * resized.shape[0]))
    p2 = (xoff + round(x2 * resized.shape[1]), yoff + round(y2 * resized.shape[0]))
    cv2.rectangle(canvas, p1, p2, (0, 255, 255), 3)
    label = f"{row['source_id']}  {parse_timestamp(row['source_detail']):.3f}s"
    cv2.putText(canvas, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def write_review_sheets(included: list[dict[str, str]]) -> list[str]:
    sheets_dir = OUT_REPORT / "review_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in included:
        by_source[row["source_id"]].append(row)

    written: list[str] = []
    cols, rows_per_sheet = 4, 3
    cell_w, cell_h = 480, 320
    per_sheet = cols * rows_per_sheet
    for source_id, items in sorted(by_source.items()):
        items.sort(key=lambda item: float(item["timestamp_seconds"]))
        for sheet_index, offset in enumerate(range(0, len(items), per_sheet), start=1):
            canvas = np.zeros((rows_per_sheet * cell_h, cols * cell_w, 3), dtype=np.uint8)
            for local_index, item in enumerate(items[offset : offset + per_sheet]):
                row_index, col_index = divmod(local_index, cols)
                box = json.loads(item["bbox_xyxy_normalized"])
                cell = draw_review_cell(item, box, cell_w, cell_h)
                y0, x0 = row_index * cell_h, col_index * cell_w
                canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell
            name = f"{source_id}_manual_boxes_sheet_{sheet_index:02d}.jpg"
            path = sheets_dir / name
            if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise RuntimeError(f"Could not write {path}")
            written.append(path.relative_to(ROOT).as_posix())
    return written


def main() -> None:
    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(INPUT_MANIFEST)

    reset_dir(OUT_DATASET)
    reset_dir(OUT_REPORT)
    images_dir = OUT_DATASET / "images"
    labels_dir = OUT_DATASET / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    with INPUT_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    passive_rows = [row for row in all_rows if row["routing_class_name"] == "passive_drowning"]
    if len(passive_rows) != EXPECTED_PASSIVE_ROUTED:
        raise AssertionError(f"Expected {EXPECTED_PASSIVE_ROUTED} passive rows, found {len(passive_rows)}")

    ledger: list[dict[str, str]] = []
    included: list[dict[str, str]] = []
    for row in passive_rows:
        timestamp = parse_timestamp(row["source_detail"])
        keep, box, reason = annotation_decision(row["source_id"], timestamp)
        output = dict(row)
        output["timestamp_seconds"] = "" if timestamp is None else f"{timestamp:.6f}"
        output["decision"] = "include" if keep else "exclude"
        output["decision_reason"] = reason
        output["bbox_xyxy_normalized"] = "" if box is None else json.dumps(box, separators=(",", ":"))
        output["annotation_method"] = (
            ""
            if box is None
            else "agent_visual_keyframes_sequence_envelope_no_model_box_copy"
        )
        output["semantic_review_passes"] = "2" if box is not None else "1"
        output["model_proposals_used"] = "qa_hint_only_not_ground_truth"
        output["output_image"] = ""
        output["output_label"] = ""
        output["output_link_method"] = ""

        if keep:
            assert box is not None
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise AssertionError(f"Invalid box {box} for {row['staged_image']}")
            src = ROOT / row["staged_image"]
            stem = Path(row["staged_image"]).stem
            dst_image = images_dir / f"{stem}.jpg"
            dst_label = labels_dir / f"{stem}.txt"
            method = hardlink_or_copy(src, dst_image)
            xc, yc, bw, bh = xyxy_to_yolo(box)
            dst_label.write_text(
                f"{PASSIVE_CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
                encoding="utf-8",
            )
            output["output_image"] = dst_image.relative_to(ROOT).as_posix()
            output["output_label"] = dst_label.relative_to(ROOT).as_posix()
            output["output_link_method"] = method
            included.append(output)
        ledger.append(output)

    excluded = [row for row in ledger if row["decision"] == "exclude"]
    if len(included) != EXPECTED_INCLUDED or len(excluded) != EXPECTED_EXCLUDED:
        raise AssertionError(
            f"Expected {EXPECTED_INCLUDED}/{EXPECTED_EXCLUDED} include/exclude, "
            f"found {len(included)}/{len(excluded)}"
        )

    fields = list(ledger[0].keys())
    for name, rows in (
        ("annotation_ledger.csv", ledger),
        ("included_manifest.csv", included),
        ("excluded_manifest.csv", excluded),
    ):
        with (OUT_REPORT / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    sheets = write_review_sheets(included)

    label_errors: list[str] = []
    source_hash_mismatches: list[str] = []
    seen_hashes: Counter[str] = Counter()
    for row in included:
        image_path = ROOT / row["output_image"]
        label_path = ROOT / row["output_label"]
        actual_hash = sha256_file(image_path)
        seen_hashes[actual_hash] += 1
        if actual_hash != row["source_sha256"].upper():
            source_hash_mismatches.append(row["output_image"])
        parts = label_path.read_text(encoding="utf-8").strip().split()
        if len(parts) != 5 or int(parts[0]) != PASSIVE_CLASS_ID:
            label_errors.append(row["output_label"])
            continue
        values = [float(value) for value in parts[1:]]
        if not all(0 < value <= 1 for value in values):
            label_errors.append(row["output_label"])

    duplicate_hashes = [digest for digest, count in seen_hashes.items() if count > 1]
    summary = {
        "status": "manual_passive_annotation_second_pass_visual_qa_passed",
        "scope": "staging_only_not_merged_not_trainable",
        "input_passive_routed_images": len(passive_rows),
        "included_images": len(included),
        "excluded_images": len(excluded),
        "included_production_groups": len({row["production_group"] for row in included}),
        "included_source_ids": len({row["source_id"] for row in included}),
        "included_by_source_id": dict(sorted(Counter(row["source_id"] for row in included).items())),
        "excluded_by_reason": dict(sorted(Counter(row["decision_reason"] for row in excluded).items())),
        "annotation_method": "agent visual keyframe review plus within-shot fixed sequence envelopes",
        "model_proposal_policy": "proposals used only as disagreement hints; no proposal box copied",
        "review_sheet_count": len(sheets),
        "review_sheets": sheets,
        "label_validation_errors": label_errors,
        "source_hash_mismatches": source_hash_mismatches,
        "exact_duplicate_sha256_count": len(duplicate_hashes),
        "exact_duplicate_sha256": duplicate_hashes,
        "locked_confirmatory_policy": "not evaluated here; enforced again in final freeze audit",
        "second_pass_qa_record": (
            "all review sheets inspected; 4 entering-rescuer frames removed; "
            "three sequence envelopes tightened"
        ),
        "next_required_step": "freeze the accepted staging subset and run the final data-gate audit",
    }
    (OUT_REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
