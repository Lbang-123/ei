#!/usr/bin/env python3
"""Create a conservative visual-review set for class-2 swimming candidates.

Only one-box, two-custom-model consensus frames with at most two COCO-person
detections are admitted to this review stage.  Selection is capped per
production group and spread over source order.  Nothing is trainable yet.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_object_annotation_proposals_v1"
    / "proposal_manifest.csv"
)
OUT = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "v7_swimming_consensus_review_v1"
)
PER_GROUP_CAP = 6


def timestamp(row: dict[str, str]) -> float:
    match = re.search(r"@([0-9]+(?:\.[0-9]+)?)s$", row["source_detail"])
    return float(match.group(1)) if match else float(row["audit_candidate_index"])


def coco_people(row: dict[str, str]) -> int:
    match = re.search(r"coco_people=(\d+)", row["proposal_note"])
    return int(match.group(1)) if match else 999


def spread_select(rows: list[dict[str, str]], cap: int) -> list[dict[str, str]]:
    rows = sorted(rows, key=lambda row: (row["source_id"], timestamp(row), row["staged_image"]))
    if len(rows) <= cap:
        return rows
    positions = [round(index * (len(rows) - 1) / (cap - 1)) for index in range(cap)]
    return [rows[position] for position in positions]


def make_cell(row: dict[str, str], width: int, height: int) -> np.ndarray:
    image = cv2.imread(str(ROOT / row["proposal_overlay"]))
    if image is None:
        raise RuntimeError(f"Could not read {row['proposal_overlay']}")
    header = 34
    usable = height - header
    scale = min(width / image.shape[1], usable / image.shape[0])
    resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    xoff = (width - resized.shape[1]) // 2
    yoff = header + (usable - resized.shape[0]) // 2
    canvas[yoff : yoff + resized.shape[0], xoff : xoff + resized.shape[1]] = resized
    text = (
        f"{row['production_group']} | {row['source_id']} | "
        f"{timestamp(row):.3f}s | coco={coco_people(row)}"
    )
    cv2.putText(canvas, text[:75], (7, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "review_sheets").mkdir(parents=True)

    with INPUT.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    eligible = [
        row
        for row in rows
        if row["routing_class_name"] == "swimming"
        and row["proposal_tier"] == "A_two_model_class_consensus"
        and int(row["proposal_box_count"]) == 1
        and coco_people(row) <= 2
    ]

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in eligible:
        grouped[row["production_group"]].append(row)
    selected = []
    for group in sorted(grouped):
        selected.extend(spread_select(grouped[group], PER_GROUP_CAP))
    selected.sort(key=lambda row: (row["production_group"], row["source_id"], timestamp(row)))

    fields = list(selected[0].keys()) + [
        "review_selection_policy",
        "visual_qa_decision",
        "visual_qa_reason",
    ]
    for row in selected:
        row["review_selection_policy"] = (
            "tier_A_single_box_coco_people_le_2_spread_max_6_per_production"
        )
        row["visual_qa_decision"] = "pending"
        row["visual_qa_reason"] = ""
    with (OUT / "review_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)

    cols, rows_per_sheet = 4, 3
    cell_w, cell_h = 480, 320
    per_sheet = cols * rows_per_sheet
    sheet_paths = []
    for sheet_number, offset in enumerate(range(0, len(selected), per_sheet), start=1):
        canvas = np.zeros((rows_per_sheet * cell_h, cols * cell_w, 3), dtype=np.uint8)
        for local_index, row in enumerate(selected[offset : offset + per_sheet]):
            y, x = divmod(local_index, cols)
            cell = make_cell(row, cell_w, cell_h)
            canvas[y * cell_h : (y + 1) * cell_h, x * cell_w : (x + 1) * cell_w] = cell
        path = OUT / "review_sheets" / f"swimming_consensus_sheet_{sheet_number:02d}.jpg"
        if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"Could not write {path}")
        sheet_paths.append(path.relative_to(ROOT).as_posix())

    summary = {
        "status": "visual_qa_pending_not_trainable",
        "eligible_before_group_cap": len(eligible),
        "selected_for_visual_review": len(selected),
        "production_groups": len(grouped),
        "per_production_group_cap": PER_GROUP_CAP,
        "selected_by_production_group": dict(
            sorted(Counter(row["production_group"] for row in selected).items())
        ),
        "review_sheet_count": len(sheet_paths),
        "review_sheets": sheet_paths,
        "selection_policy": (
            "routing=swimming; tier=A two-model class consensus; one box; "
            "COCO people <=2; temporal spread; max 6 per production group"
        ),
        "next_required_step": "inspect every sheet and explicitly accept or reject every row",
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
