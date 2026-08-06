#!/usr/bin/env python3
"""Create the second-pass confirmatory candidates without model feedback."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "datasets" / "drowning_locked_confirmatory_v2_candidates"
V3 = ROOT / "datasets" / "drowning_locked_confirmatory_v3_candidates"
REPORT = ROOT / "reports" / "locked_confirmatory_v3"
ACTIVE_VIDEO = (
    ROOT
    / "datasets"
    / "_staging"
    / "locked_holdout_sources"
    / "proxy"
    / "DOD_110843934_review.mp4"
)
ACTIVE_PAGE = (
    "https://www.dvidshub.net/video/954300/"
    "train-trainer-rescue-watercraft-course-mcbh"
)
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def v2_decision(row: dict[str, str]) -> tuple[str, str]:
    stem = row["source_stem"]
    frame = int(row["source_frame_index"])
    if stem == "DOD_110843934":
        return "replace_with_locked_10fps_interval", (
            "replace sparse routing samples with the reviewed pre-contact interval"
        )
    if stem == "DOD_100772891" and frame >= 1219:
        return "reject", "multi-person surface drill; target set is not unambiguous"
    if stem == "DOD_110479995" and 290 <= frame <= 1658:
        return "reject", (
            "empty rescue equipment, pool instruction, or pre-entry transition"
        )
    return "keep", "behavior remains unambiguous in shuffled still-image review"


def extract_active_frames(output_dir: Path) -> list[dict[str, object]]:
    # 59.94-fps source, sampled every six source frames (approximately 10 fps).
    # The interval ends before first physical rescuer-victim contact.
    target_frames = list(range(2697, 2914, 6))
    target_set = set(target_frames)
    capture = cv2.VideoCapture(str(ACTIVE_VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {ACTIVE_VIDEO}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    rows: list[dict[str, object]] = []
    frame_index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if frame_index in target_set:
            output_name = (
                f"DOD_110843934_{frame_index:07d}_active_drowning.jpg"
            )
            output_path = output_dir / output_name
            if not cv2.imwrite(
                str(output_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            ):
                raise RuntimeError(f"cannot write {output_path}")
            rows.append(
                {
                    "image": output_path.relative_to(V3).as_posix(),
                    "source_stem": "DOD_110843934",
                    "dvids_video_id": "954300",
                    "source_frame_index": frame_index,
                    "timestamp_s": f"{frame_index / fps:.6f}",
                    "intended_class_id": 0,
                    "intended_class_name": CLASS_NAMES[0],
                    "annotation_status": "second_pass_candidate_not_ground_truth",
                    "rationale": (
                        "visible raised-arm staged distress before physical pickup"
                    ),
                    "page_url": ACTIVE_PAGE,
                    "semantic_pass_1": "keep_active_pre_contact",
                    "semantic_pass_2": "keep_active_pre_contact",
                    "review_note": (
                        "adjacent frames retained for detector evaluation; cluster by source"
                    ),
                }
            )
        frame_index += 1
        if frame_index > target_frames[-1]:
            break
    capture.release()
    found = {int(row["source_frame_index"]) for row in rows}
    missing = target_set - found
    if missing:
        raise RuntimeError(f"active extraction missing frames: {sorted(missing)}")
    return rows


def main() -> int:
    if V3.exists() or REPORT.exists():
        raise FileExistsError("v3 output already exists; archived curation is immutable")
    output_dir = V3 / "images" / "test"
    output_dir.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    with (V2 / "candidate_manifest.csv").open(encoding="utf-8", newline="") as handle:
        v2_rows = list(csv.DictReader(handle))

    final_rows: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []
    for row in v2_rows:
        decision, reason = v2_decision(row)
        decisions.append(
            {
                "image": row["image"],
                "source_stem": row["source_stem"],
                "source_frame_index": row["source_frame_index"],
                "timestamp_s": row["timestamp_s"],
                "routing_class": row["intended_class_name"],
                "second_pass_decision": decision,
                "second_pass_reason": reason,
                "review_basis": "shuffled still-image sheet plus archived source timeline",
                "model_feedback_used": "no",
            }
        )
        if decision != "keep":
            continue
        source = V2 / row["image"]
        destination = output_dir / source.name
        os.link(source, destination)
        final_rows.append(
            {
                "image": destination.relative_to(V3).as_posix(),
                "source_stem": row["source_stem"],
                "dvids_video_id": row["dvids_video_id"],
                "source_frame_index": row["source_frame_index"],
                "timestamp_s": row["timestamp_s"],
                "intended_class_id": row["intended_class_id"],
                "intended_class_name": row["intended_class_name"],
                "annotation_status": "second_pass_candidate_not_ground_truth",
                "rationale": row["rationale"],
                "page_url": row["page_url"],
                "semantic_pass_1": row["v1_semantic_decision"],
                "semantic_pass_2": "keep",
                "review_note": reason,
            }
        )

    final_rows.extend(extract_active_frames(output_dir))
    final_rows.sort(key=lambda row: (str(row["source_stem"]), int(row["source_frame_index"])))

    fields = list(final_rows[0])
    with (V3 / "candidate_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(final_rows)
    with (REPORT / "second_pass_semantic_decisions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    source_counts: dict[str, int] = {}
    hashes = []
    for row in final_rows:
        path = V3 / str(row["image"])
        class_counts[str(row["intended_class_name"])] += 1
        stem = str(row["source_stem"])
        source_counts[stem] = source_counts.get(stem, 0) + 1
        hashes.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256(path),
            }
        )
    with (REPORT / "candidate_hashes.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "sha256"))
        writer.writeheader()
        writer.writerows(hashes)

    summary = {
        "status": "second_pass_candidates_only_not_ground_truth",
        "candidate_frames": len(final_rows),
        "source_frame_counts": source_counts,
        "routing_class_frame_counts": class_counts,
        "semantic_second_pass_complete": True,
        "bounding_boxes_complete": False,
        "drowning_model_feedback_used": False,
        "active_source_limitation": (
            "active frames come from one capture session and must be clustered together"
        ),
    }
    (REPORT / "curation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

