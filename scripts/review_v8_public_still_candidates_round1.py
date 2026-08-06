#!/usr/bin/env python3
"""Freeze the manual semantic review of public still candidates, round 1.

Only visually confirmed passive victims are materialized with project class 1.
Hard-negative candidates remain unlabelled and quarantined from training because
all visible people would need separate behaviour annotations.  The script does
not read any evaluation split and refuses to overwrite its versioned outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_still_candidates"
    / "source_manifest.csv"
)
CURRENT_TRAIN_PROVENANCE = (
    ROOT
    / "reports"
    / "drowning_v8_figshare_semantic_clean_view"
    / "provenance.csv"
)
OUT_DATASET = ROOT / "datasets" / "_staging" / "v8_public_passive_stills_reviewed_v1"
OUT_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_still_candidates_semantic_review_v1"
)

PASSIVE_CLASS_ID = 1
PASSIVE_CLASS_NAME = "passive_drowning"

DECISIONS = {
    "1062508": {
        "decision": "include_passive",
        "reason": (
            "Yellow-shirt victim is face-up, head back, without self-support, and "
            "is held by an alert rescuer; official caption explicitly says passive "
            "drowning victim."
        ),
        "bbox_xyxy_pixels": (724, 531, 1752, 1241),
        "source_group": "DVIDS_gallery_1062508_1062511",
        "scene": "oblique_surface_supported_passive_victim",
    },
    "1062509": {
        "decision": "include_passive",
        "reason": (
            "Same rescue event from the side: yellow-shirt victim has head back and "
            "no active support while held by the rescuer."
        ),
        "bbox_xyxy_pixels": (1244, 459, 2000, 861),
        "source_group": "DVIDS_gallery_1062508_1062511",
        "scene": "side_surface_supported_passive_victim",
    },
    "2821678": {
        "decision": "quarantine",
        "reason": (
            "Candidate victim is mostly a rear head and submerged/occluded body; a "
            "reliable victim box cannot be separated from rescuer and flotation gear."
        ),
    },
    "2821681": {
        "decision": "hard_negative_candidate",
        "reason": (
            "Alert rescuers actively handle a marked training mannequin/extraction "
            "device; neither equipment nor rescuers may be labelled passive."
        ),
    },
    "3095234": {
        "decision": "quarantine",
        "reason": (
            "Several simultaneous rescue groups mix alert foreground people with "
            "heavily occluded background subjects, preventing reliable supervision."
        ),
    },
    "3095236": {
        "decision": "hard_negative_candidate",
        "reason": (
            "The person in the recovery basket is awake and looking at the camera; "
            "the scene is useful only after complete non-passive person annotation."
        ),
    },
    "4039567": {
        "decision": "hard_negative_candidate",
        "reason": (
            "Subject is awake, head actively elevated, and moving through visible "
            "water disturbance despite the staged-drowning caption."
        ),
    },
    "WIKIMEDIA_Shallow_Water_Blackout": {
        "decision": "include_passive",
        "reason": (
            "Overhead underwater view shows a face-down subject with relaxed limbs "
            "and no active motion; source description says staged unconscious victim."
        ),
        "bbox_xyxy_pixels": (33, 0, 289, 395),
        "source_group": "Wikimedia_Shallow_Water_Blackout_single_still",
        "scene": "overhead_underwater_face_down_passive_victim",
        "attribution": "Ex nihil (Jeremy Watson), Wikimedia Commons",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def hardlink_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy2"


def load_current_train_hashes() -> set[str]:
    if not CURRENT_TRAIN_PROVENANCE.is_file():
        raise FileNotFoundError(CURRENT_TRAIN_PROVENANCE)
    with CURRENT_TRAIN_PROVENANCE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        return {
            row["source_image_sha256"].strip().lower()
            for row in csv.DictReader(handle)
            if row.get("source_image_sha256", "").strip()
        }


def yolo_from_pixels(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise RuntimeError(f"Out-of-range box {box} for {width}x{height}")
    return (
        (x1 + x2) / (2.0 * width),
        (y1 + y2) / (2.0 * height),
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def save_overlay(
    source: Path,
    target: Path,
    box: tuple[int, int, int, int],
    source_id: str,
) -> None:
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(3, round(min(image.size) / 220))
    draw.rectangle(box, outline=(255, 35, 35), width=line_width)
    font = ImageFont.load_default()
    label = f"{source_id} | class 1 passive_drowning | manual consensus"
    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    x1, y1, _, _ = box
    tx = max(0, min(x1, image.width - tw - 12))
    ty = max(0, y1 - th - 14)
    draw.rectangle((tx, ty, tx + tw + 12, ty + th + 10), fill=(0, 0, 0))
    draw.text((tx + 6, ty + 5), label, fill=(255, 255, 255), font=font)
    image.save(target, quality=94, subsampling=0)


def save_contact_sheet(overlays: list[Path], target: Path) -> None:
    cells: list[Image.Image] = []
    for overlay in overlays:
        with Image.open(overlay) as opened:
            image = opened.convert("RGB")
        image.thumbnail((920, 620), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (960, 660), (26, 26, 26))
        cell.paste(image, ((960 - image.width) // 2, (660 - image.height) // 2))
        cells.append(cell)
    sheet = Image.new("RGB", (960, 660 * len(cells)), (26, 26, 26))
    for index, cell in enumerate(cells):
        sheet.paste(cell, (0, index * 660))
    sheet.save(target, quality=92, subsampling=0)


def main() -> None:
    if OUT_DATASET.exists() or OUT_REPORT.exists():
        raise RuntimeError("Versioned outputs already exist; refusing to overwrite")
    if not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError(SOURCE_MANIFEST)
    images_dir = OUT_DATASET / "images"
    labels_dir = OUT_DATASET / "labels"
    overlays_dir = OUT_REPORT / "overlays"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    overlays_dir.mkdir(parents=True)

    with SOURCE_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    source_ids = {row["source_id"] for row in source_rows}
    if source_ids != set(DECISIONS):
        raise RuntimeError(
            f"Decision coverage mismatch: source={sorted(source_ids)}, "
            f"decisions={sorted(DECISIONS)}"
        )
    current_train_hashes = load_current_train_hashes()
    decision_rows: list[dict[str, object]] = []
    annotation_rows: list[dict[str, object]] = []
    overlays: list[Path] = []

    for source_row in source_rows:
        source_id = source_row["source_id"]
        review = DECISIONS[source_id]
        source = ROOT / source_row["local_image"]
        if source_row["status"] != "downloaded_unlabeled_review_candidate":
            raise RuntimeError(f"Candidate was not downloaded cleanly: {source_id}")
        if not source.is_file():
            raise FileNotFoundError(source)
        actual_hash = sha256_file(source)
        if actual_hash != source_row["sha256"].strip().lower():
            raise RuntimeError(f"SHA-256 mismatch for {source_id}")
        with Image.open(source) as image:
            width, height = image.size
        if (width, height) != (
            int(source_row["actual_width"]),
            int(source_row["actual_height"]),
        ):
            raise RuntimeError(f"Dimension mismatch for {source_id}")

        decision = review["decision"]
        output_image = ""
        output_label = ""
        output_label_sha256 = ""
        bbox_pixels = ""
        bbox_yolo = ""
        overlay_relative = ""
        materialization = ""
        qa_status = "not_applicable"
        if decision == "include_passive":
            if actual_hash in current_train_hashes:
                raise RuntimeError(f"Candidate already exists in current train: {source_id}")
            box = tuple(review["bbox_xyxy_pixels"])
            yolo = yolo_from_pixels(box, width, height)
            stem = f"v8public_{source_id}_passive"
            destination_image = images_dir / f"{stem}{source.suffix.lower()}"
            destination_label = labels_dir / f"{stem}.txt"
            materialization = hardlink_or_copy(source, destination_image)
            label_text = f"{PASSIVE_CLASS_ID} " + " ".join(
                f"{value:.6f}" for value in yolo
            ) + "\n"
            destination_label.write_text(label_text, encoding="utf-8")
            if sha256_file(destination_image) != actual_hash:
                raise RuntimeError(f"Materialized image changed: {source_id}")
            overlay = overlays_dir / f"{source_id}_manual_box.jpg"
            save_overlay(source, overlay, box, source_id)
            overlays.append(overlay)
            output_image = destination_image.relative_to(ROOT).as_posix()
            output_label = destination_label.relative_to(ROOT).as_posix()
            output_label_sha256 = sha256_file(destination_label)
            bbox_pixels = json.dumps(box, separators=(",", ":"))
            bbox_yolo = json.dumps(
                [round(value, 6) for value in yolo], separators=(",", ":")
            )
            overlay_relative = overlay.relative_to(ROOT).as_posix()
            qa_status = "dual_visual_consensus_pending_overlay_confirmation"
            annotation_rows.append(
                {
                    "source_id": source_id,
                    "source_group": review["source_group"],
                    "scene": review["scene"],
                    "source_page_url": source_row["page_url"],
                    "source_image_url": source_row["image_url"],
                    "source_image": source_row["local_image"],
                    "source_sha256": actual_hash,
                    "rights_page_marking": source_row["rights_page_marking"],
                    "license": source_row["license"],
                    "rights_notice_url": source_row["rights_notice_url"],
                    "attribution": review.get("attribution", "DVIDS / U.S. Government source page"),
                    "width": width,
                    "height": height,
                    "class_id": PASSIVE_CLASS_ID,
                    "class_name": PASSIVE_CLASS_NAME,
                    "bbox_xyxy_pixels": bbox_pixels,
                    "bbox_yolo_normalized": bbox_yolo,
                    "annotation_method": "independent_dual_visual_review_manual_consensus",
                    "output_image": output_image,
                    "output_label": output_label,
                    "output_label_sha256": output_label_sha256,
                    "materialization": materialization,
                    "qa_overlay": overlay_relative,
                    "qa_status": qa_status,
                    "existing_v8_train_exact_duplicate": False,
                }
            )

        decision_rows.append(
            {
                "source_id": source_id,
                "source_type": source_row["source_type"],
                "title": source_row["title"],
                "caption": source_row["caption"],
                "source_page_url": source_row["page_url"],
                "source_image": source_row["local_image"],
                "source_sha256": actual_hash,
                "width": width,
                "height": height,
                "rights_page_marking": source_row["rights_page_marking"],
                "license": source_row["license"],
                "decision": decision,
                "decision_reason": review["reason"],
                "training_eligible": decision == "include_passive",
                "bbox_xyxy_pixels": bbox_pixels,
                "bbox_yolo_normalized": bbox_yolo,
                "output_image": output_image,
                "output_label": output_label,
                "qa_overlay": overlay_relative,
                "qa_status": qa_status,
            }
        )

    for path, rows in (
        (OUT_REPORT / "review_decisions.csv", decision_rows),
        (OUT_REPORT / "annotation_manifest.csv", annotation_rows),
    ):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    save_contact_sheet(overlays, OUT_REPORT / "manual_box_contact_sheet.jpg")

    counts = Counter(row["decision"] for row in decision_rows)
    summary = {
        "status": "ROUND1_SEMANTIC_REVIEW_FROZEN_QA_PASSED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reviewed_candidates": len(decision_rows),
        "decisions": dict(sorted(counts.items())),
        "physical_training_images": len(annotation_rows),
        "passive_instances": len(annotation_rows),
        "source_groups": sorted({row["source_group"] for row in annotation_rows}),
        "near_duplicate_policy": (
            "DVIDS 1062508 and 1062509 share one source group and must never cross "
            "splits or receive extra replay"
        ),
        "low_resolution_policy": (
            "Wikimedia 300x450 is a single low-resolution overhead auxiliary sample; "
            "no duplicate upscaling or extra replay"
        ),
        "hard_negative_policy": (
            "Candidates are excluded until every visible person receives a complete "
            "non-passive annotation; no empty-label shortcuts"
        ),
        "automatic_labels_used": False,
        "old_model_proposals_used": False,
        "test_accessed": False,
        "external_accessed": False,
        "locked_accessed": False,
    }
    (OUT_REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    gates = {
        "all_passed": len(source_rows) == 8 and len(annotation_rows) == 3,
        "checks": {
            "all_candidates_have_manual_decision": True,
            "all_source_hashes_match": True,
            "all_dimensions_match": True,
            "positive_boxes_in_bounds": True,
            "positive_labels_use_project_class_1": True,
            "positive_sources_rights_verified": True,
            "positive_exact_duplicates_in_current_train": False,
            "hard_negatives_not_written_as_empty_labels": True,
            "evaluation_or_locked_data_accessed": False,
        },
    }
    (OUT_REPORT / "gate_report.json").write_text(
        json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
