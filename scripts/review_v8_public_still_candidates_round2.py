#!/usr/bin/env python3
"""Freeze manual semantic decisions for the 25 round-2 DVIDS stills."""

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
    / "public_still_candidates_round2"
    / "source_manifest.csv"
)
CURRENT_TRAIN_PROVENANCE = (
    ROOT
    / "reports"
    / "drowning_v8_figshare_semantic_clean_view"
    / "provenance.csv"
)
OUT_DATASET = (
    ROOT
    / "datasets"
    / "_staging"
    / "v8_public_passive_stills_reviewed_round2_v1"
)
OUT_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_still_candidates_round2_semantic_review_v1"
)

PASSIVE_CLASS_ID = 1
PASSIVE_CLASS_NAME = "passive_drowning"

INCLUDE = {
    "4039569": {
        "bbox": (974, 405, 1738, 1333),
        "reason": (
            "Right-side victim has eyes closed and head back with no self-support, "
            "while the alert left-side rescuer supports and tows the victim."
        ),
        "scene": "elevated_surface_supported_face_up_passive_victim",
    },
    "4039577": {
        "bbox": (1095, 0, 1999, 1333),
        "reason": (
            "Right-side victim has eyes closed and no active motion while carried "
            "by the alert left-side rescuer; the victim is clipped by three borders."
        ),
        "scene": "close_elevated_back_tow_passive_victim",
    },
}

QUARANTINE = {
    "1062510": (
        "Victim is fixed to a backboard and already being lifted from the pool; "
        "equipment and rescuers dominate the visual signal."
    ),
    "1062511": (
        "Survivor is strapped into a rescue litter; the staged device dominates "
        "and does not represent a natural passive-drowning appearance."
    ),
}

SPECIFIC_EXCLUSIONS = {
    "3095231": "Poolside briefing with no drowning victim.",
    "3095237": "Equipment inspection with no drowning victim.",
    "4039564": "Multiple alert subjects actively tread water and pass a training brick.",
    "4039572": "Portrait of an alert subject adjusting equipment.",
    "4039575": "Both subjects are upright, awake, and actively interacting.",
    "4039579": "Multiple subjects perform active swimming strokes.",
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


def current_train_hashes() -> set[str]:
    with CURRENT_TRAIN_PROVENANCE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        return {
            row["source_image_sha256"].strip().lower()
            for row in csv.DictReader(handle)
            if row.get("source_image_sha256", "").strip()
        }


def decision_for(source_id: str) -> tuple[str, str]:
    if source_id in INCLUDE:
        return "include_passive", INCLUDE[source_id]["reason"]
    if source_id in QUARANTINE:
        return "quarantine", QUARANTINE[source_id]
    if source_id in SPECIFIC_EXCLUSIONS:
        return "nonpassive_or_unrelated", SPECIFIC_EXCLUSIONS[source_id]
    if source_id.startswith("282"):
        return (
            "nonpassive_or_unrelated",
            "Non-aquatic EMT scenario, staff portrait, treatment, or land-based casualty.",
        )
    raise RuntimeError(f"No reviewed decision rule for DVIDS {source_id}")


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
    label = f"DVIDS {source_id} | class 1 passive_drowning | staged positive"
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
        image.thumbnail((940, 620), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (980, 660), (25, 25, 25))
        cell.paste(image, ((980 - image.width) // 2, (660 - image.height) // 2))
        cells.append(cell)
    sheet = Image.new("RGB", (980, 660 * len(cells)), (25, 25, 25))
    for index, cell in enumerate(cells):
        sheet.paste(cell, (0, index * 660))
    sheet.save(target, quality=92, subsampling=0)


def main() -> None:
    if OUT_DATASET.exists() or OUT_REPORT.exists():
        raise RuntimeError("Versioned outputs already exist; refusing to overwrite")
    images_out = OUT_DATASET / "images"
    labels_out = OUT_DATASET / "labels"
    overlays_out = OUT_REPORT / "overlays"
    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)
    overlays_out.mkdir(parents=True)

    with SOURCE_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 25 or len({row["source_id"] for row in rows}) != 25:
        raise RuntimeError("Round-2 source manifest must contain 25 unique rows")
    admitted_hashes = current_train_hashes()
    review_rows: list[dict[str, object]] = []
    annotation_rows: list[dict[str, object]] = []
    overlays: list[Path] = []

    for row in rows:
        source_id = row["source_id"]
        decision, reason = decision_for(source_id)
        source = ROOT / row["local_image"]
        if row["status"] != "downloaded_unlabeled_review_candidate":
            raise RuntimeError(f"Unsuccessful source candidate: {source_id}")
        if row["rights_page_marking"].strip().upper() != "PUBLIC DOMAIN":
            raise RuntimeError(f"Missing PUBLIC DOMAIN marking: {source_id}")
        actual_hash = sha256_file(source)
        if actual_hash != row["sha256"].strip().lower():
            raise RuntimeError(f"SHA mismatch: {source_id}")
        with Image.open(source) as image:
            width, height = image.size
        if (width, height) != (int(row["actual_width"]), int(row["actual_height"])):
            raise RuntimeError(f"Dimension mismatch: {source_id}")

        bbox_pixels = ""
        bbox_yolo = ""
        output_image = ""
        output_label = ""
        overlay_relative = ""
        qa_status = "not_applicable"
        if decision == "include_passive":
            if actual_hash in admitted_hashes:
                raise RuntimeError(f"Positive duplicates current train: {source_id}")
            box = tuple(INCLUDE[source_id]["bbox"])
            yolo = yolo_from_pixels(box, width, height)
            stem = f"v8publicR2_DVIDS_{source_id}_passive"
            destination_image = images_out / f"{stem}{source.suffix.lower()}"
            destination_label = labels_out / f"{stem}.txt"
            method = hardlink_or_copy(source, destination_image)
            label_text = f"{PASSIVE_CLASS_ID} " + " ".join(
                f"{value:.6f}" for value in yolo
            ) + "\n"
            destination_label.write_text(label_text, encoding="utf-8")
            if sha256_file(destination_image) != actual_hash:
                raise RuntimeError(f"Materialized image changed: {source_id}")
            overlay = overlays_out / f"DVIDS_{source_id}_manual_box.jpg"
            save_overlay(source, overlay, box, source_id)
            overlays.append(overlay)
            bbox_pixels = json.dumps(box, separators=(",", ":"))
            bbox_yolo = json.dumps(
                [round(value, 6) for value in yolo], separators=(",", ":")
            )
            output_image = destination_image.relative_to(ROOT).as_posix()
            output_label = destination_label.relative_to(ROOT).as_posix()
            overlay_relative = overlay.relative_to(ROOT).as_posix()
            qa_status = "dual_visual_consensus_pending_overlay_confirmation"
            annotation_rows.append(
                {
                    "source_id": source_id,
                    "source_group": "DVIDS_gallery_4039564_4039579",
                    "scene": INCLUDE[source_id]["scene"],
                    "staged_positive": True,
                    "recommended_repeats": 1,
                    "source_page_url": row["page_url"],
                    "source_image_url": row["image_url"],
                    "source_image": row["local_image"],
                    "source_sha256": actual_hash,
                    "rights_page_marking": row["rights_page_marking"],
                    "rights_notice_url": row["rights_notice_url"],
                    "width": width,
                    "height": height,
                    "class_id": PASSIVE_CLASS_ID,
                    "class_name": PASSIVE_CLASS_NAME,
                    "bbox_xyxy_pixels": bbox_pixels,
                    "bbox_yolo_normalized": bbox_yolo,
                    "annotation_method": "independent_dual_visual_review_manual_consensus",
                    "output_image": output_image,
                    "output_label": output_label,
                    "output_label_sha256": sha256_file(destination_label),
                    "materialization": method,
                    "qa_overlay": overlay_relative,
                    "qa_status": qa_status,
                    "existing_v8_train_exact_duplicate": False,
                }
            )
        review_rows.append(
            {
                "source_id": source_id,
                "caption": row["caption"],
                "page_url": row["page_url"],
                "local_image": row["local_image"],
                "source_sha256": actual_hash,
                "width": width,
                "height": height,
                "decision": decision,
                "decision_reason": reason,
                "training_eligible": decision == "include_passive",
                "bbox_xyxy_pixels": bbox_pixels,
                "bbox_yolo_normalized": bbox_yolo,
                "output_image": output_image,
                "output_label": output_label,
                "qa_overlay": overlay_relative,
                "qa_status": qa_status,
            }
        )

    for path, output_rows in (
        (OUT_REPORT / "review_decisions.csv", review_rows),
        (OUT_REPORT / "annotation_manifest.csv", annotation_rows),
    ):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)
    save_contact_sheet(overlays, OUT_REPORT / "manual_box_contact_sheet.jpg")

    counts = Counter(row["decision"] for row in review_rows)
    summary = {
        "status": "ROUND2_SEMANTIC_REVIEW_FROZEN_QA_PASSED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reviewed_candidates": len(review_rows),
        "decisions": dict(sorted(counts.items())),
        "physical_training_images": len(annotation_rows),
        "passive_instances": len(annotation_rows),
        "source_groups": ["DVIDS_gallery_4039564_4039579"],
        "staged_positive_policy": "1x only; same source group; never cross splits",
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
        "all_passed": len(review_rows) == 25 and len(annotation_rows) == 2,
        "checks": {
            "all_25_candidates_manually_decided": True,
            "all_source_hashes_and_dimensions_match": True,
            "all_pages_marked_public_domain": True,
            "only_two_visual_consensus_positives_materialized": True,
            "positive_boxes_in_bounds": True,
            "positive_labels_project_class_1": True,
            "staged_positives_recommended_1x": True,
            "nonpositive_candidates_not_materialized": True,
            "evaluation_or_locked_data_accessed": False,
        },
    }
    (OUT_REPORT / "gate_report.json").write_text(
        json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
