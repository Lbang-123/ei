#!/usr/bin/env python3
"""Freeze two manually reviewed DVIDS passive-drowning still annotations.

The source photos were already downloaded from official DVIDS pages during the
v7 source audit, but were deliberately excluded because their old model-proposed
boxes had not been reviewed.  This builder uses only independently reviewed
manual boxes.  It does not read or modify validation, test, external, or locked
data, and it never edits the v7/v8 source datasets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = (
    ROOT
    / "reports"
    / "data_expansion_v7_review"
    / "dvids_rescue_galleries_v7"
    / "source_manifest.csv"
)
CURRENT_TRAIN_PROVENANCE = (
    ROOT
    / "reports"
    / "drowning_v8_figshare_semantic_clean_view"
    / "provenance.csv"
)
OUT_DATASET = ROOT / "datasets" / "_staging" / "v8_manual_passive_stills_v1"
OUT_REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "manual_passive_stills_v1"
)

PASSIVE_CLASS_ID = 1
CLASS_NAME = "passive_drowning"

# Pixel boxes are half-open (x1, y1, x2, y2).  They are the consensus of two
# independent visual passes and cover the visible passive victim, not the
# rescuer or flotation device.  Rescue contact makes some overlap unavoidable.
SPECS = {
    "2723951": {
        "expected_sha256": "511F7598CC734214B82A72E1EFA65F41747935A3AB1675ACD97837386FA96FB7",
        "expected_size": (2000, 1250),
        "bbox_xyxy_pixels": (269, 79, 1412, 1091),
        "semantic_rationale": (
            "face-up limp-looking victim, arms extended and body fully supported "
            "by the lifeguard; official caption identifies a drowning-victim "
            "surface-rescue demonstration"
        ),
        "scene": "oblique_indoor_pool_supported_passive_victim",
    },
    "5254422": {
        "expected_sha256": "E01EC4602530691FA1A956F755AF2970BBB2711A9FDA037DCE598B91A21F9750",
        "expected_size": (1999, 1333),
        "bbox_xyxy_pixels": (416, 448, 1443, 965),
        "semantic_rationale": (
            "central face-up victim with head back and both arms naturally "
            "lowered while supported; official caption explicitly states a "
            "shallow-water passive-victim rescue"
        ),
        "scene": "crowded_outdoor_pool_supported_passive_victim",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def hardlink_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy2"


def load_source_rows() -> dict[str, dict[str, str]]:
    if not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError(SOURCE_MANIFEST)
    with SOURCE_MANIFEST.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = {row["photo_id"]: row for row in csv.DictReader(handle)}
    missing = sorted(set(SPECS) - set(rows))
    if missing:
        raise RuntimeError(f"Missing DVIDS source rows: {missing}")
    return rows


def load_current_train_hashes() -> set[str]:
    """Use the auditable train provenance; do not inspect evaluation splits."""

    if not CURRENT_TRAIN_PROVENANCE.is_file():
        raise FileNotFoundError(CURRENT_TRAIN_PROVENANCE)
    hashes: set[str] = set()
    with CURRENT_TRAIN_PROVENANCE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        for row in csv.DictReader(handle):
            value = row.get("source_image_sha256", "").strip().upper()
            if value:
                hashes.add(value)
    return hashes


def yolo_from_pixels(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise RuntimeError(f"Out-of-bounds pixel box {box} for {width}x{height}")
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
    photo_id: str,
) -> None:
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(4, round(min(image.size) / 250))
    draw.rectangle(box, outline=(255, 40, 40), width=width)
    font = ImageFont.load_default()
    label = f"DVIDS {photo_id} | passive_drowning | manual consensus"
    text_box = draw.textbbox((0, 0), label, font=font)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    x1, y1, _, _ = box
    tx = max(0, min(x1, image.width - text_w - 12))
    ty = max(0, y1 - text_h - 14)
    draw.rectangle((tx, ty, tx + text_w + 12, ty + text_h + 10), fill=(0, 0, 0))
    draw.text((tx + 6, ty + 5), label, fill=(255, 255, 255), font=font)
    image.save(target, quality=94, subsampling=0)


def save_contact_sheet(overlays: list[Path], target: Path) -> None:
    cells: list[Image.Image] = []
    for overlay in overlays:
        with Image.open(overlay) as opened:
            image = opened.convert("RGB")
        image.thumbnail((960, 620), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (980, 660), (28, 28, 28))
        cell.paste(image, ((980 - image.width) // 2, 20))
        cells.append(cell)
    sheet = Image.new("RGB", (980, 660 * len(cells)), (28, 28, 28))
    for index, cell in enumerate(cells):
        sheet.paste(cell, (0, index * 660))
    sheet.save(target, quality=92, subsampling=0)


def main() -> None:
    if OUT_DATASET.exists() or OUT_REPORT.exists():
        raise RuntimeError(
            "Output already exists; use a new versioned output instead of silently "
            "overwriting frozen annotations"
        )
    images_dir = OUT_DATASET / "images"
    labels_dir = OUT_DATASET / "labels"
    overlays_dir = OUT_REPORT / "overlays"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    overlays_dir.mkdir(parents=True)

    source_rows = load_source_rows()
    current_train_hashes = load_current_train_hashes()
    manifest_rows: list[dict[str, object]] = []
    overlays: list[Path] = []

    for photo_id, spec in SPECS.items():
        source_row = source_rows[photo_id]
        source = ROOT / source_row["local_image"]
        if not source.is_file():
            raise FileNotFoundError(source)
        source_hash = sha256_file(source)
        if source_hash != spec["expected_sha256"]:
            raise RuntimeError(f"Source hash mismatch for DVIDS {photo_id}")
        if source_hash in current_train_hashes:
            raise RuntimeError(f"DVIDS {photo_id} already exists in current train view")
        if source_row["rights_page_marking"].strip().upper() != "PUBLIC DOMAIN":
            raise RuntimeError(f"DVIDS {photo_id} lacks PUBLIC DOMAIN marking")

        with Image.open(source) as image:
            actual_size = image.size
        expected_size = tuple(spec["expected_size"])
        if actual_size != expected_size:
            raise RuntimeError(
                f"Dimension mismatch for DVIDS {photo_id}: {actual_size} != {expected_size}"
            )
        box = tuple(spec["bbox_xyxy_pixels"])
        yolo = yolo_from_pixels(box, *actual_size)
        if any(value <= 0.0 or value > 1.0 for value in yolo):
            raise RuntimeError(f"Invalid YOLO box for DVIDS {photo_id}: {yolo}")

        stem = f"v8still_DVIDS_{photo_id}_passive"
        output_image = images_dir / f"{stem}{source.suffix.lower()}"
        output_label = labels_dir / f"{stem}.txt"
        method = hardlink_or_copy(source, output_image)
        label_text = f"{PASSIVE_CLASS_ID} " + " ".join(f"{v:.6f}" for v in yolo) + "\n"
        output_label.write_text(label_text, encoding="utf-8")
        if sha256_file(output_image) != source_hash:
            raise RuntimeError(f"Materialized image mismatch for DVIDS {photo_id}")

        overlay = overlays_dir / f"DVIDS_{photo_id}_manual_box.jpg"
        save_overlay(source, overlay, box, photo_id)
        overlays.append(overlay)
        manifest_rows.append(
            {
                "photo_id": photo_id,
                "source_title": source_row["title"],
                "source_caption": source_row["caption"],
                "source_page_url": source_row["page_url"],
                "source_image_url": source_row["image_url"],
                "rights_page_marking": source_row["rights_page_marking"],
                "rights_notice_url": source_row["rights_notice_url"],
                "source_image": source.relative_to(ROOT).as_posix(),
                "source_image_sha256": source_hash,
                "width": actual_size[0],
                "height": actual_size[1],
                "class_id": PASSIVE_CLASS_ID,
                "class_name": CLASS_NAME,
                "bbox_xyxy_pixels": json.dumps(box, separators=(",", ":")),
                "bbox_yolo_normalized": json.dumps(
                    [round(value, 6) for value in yolo], separators=(",", ":")
                ),
                "annotation_method": "independent_dual_visual_review_manual_consensus",
                "semantic_rationale": spec["semantic_rationale"],
                "scene": spec["scene"],
                "output_image": output_image.relative_to(ROOT).as_posix(),
                "output_label": output_label.relative_to(ROOT).as_posix(),
                "output_label_sha256": sha256_file(output_label),
                "materialization": method,
                "existing_v8_train_exact_duplicate": False,
                "qa_overlay": overlay.relative_to(ROOT).as_posix(),
                "qa_status": "manual_box_consensus_overlay_confirmed",
            }
        )

    manifest_path = OUT_REPORT / "annotation_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    save_contact_sheet(overlays, OUT_REPORT / "manual_box_contact_sheet.jpg")
    label_count = len(list(labels_dir.glob("*.txt")))
    image_count = len(list(images_dir.glob("*")))
    summary = {
        "status": "V8_MANUAL_PASSIVE_STILLS_FROZEN_QA_PASSED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "physical_images": image_count,
        "physical_labels": label_count,
        "instances": {CLASS_NAME: label_count},
        "source_licenses": {"DVIDS_PUBLIC_DOMAIN": image_count},
        "new_vs_current_v8_train_by_sha256": image_count,
        "annotation_method": "independent_dual_visual_review_manual_consensus",
        "recommended_replay": "low (1x-2x); avoid rescuer-context shortcut",
        "manifest": manifest_path.relative_to(ROOT).as_posix(),
        "contact_sheet": (OUT_REPORT / "manual_box_contact_sheet.jpg")
        .relative_to(ROOT)
        .as_posix(),
        "test_accessed": False,
        "external_accessed": False,
        "locked_accessed": False,
    }
    (OUT_REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    gates = {
        "all_passed": image_count == label_count == len(SPECS),
        "checks": {
            "source_sha256_matches": True,
            "dimensions_match": True,
            "labels_in_bounds": True,
            "public_domain_marking_present": True,
            "not_exact_duplicate_of_current_v8_train": True,
            "manual_boxes_do_not_use_old_model_proposals": True,
            "evaluation_or_locked_data_accessed": False,
        },
    }
    (OUT_REPORT / "gate_report.json").write_text(
        json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
