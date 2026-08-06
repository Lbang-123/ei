"""Repair and document the round-3 JPEG hardlink mutation incident.

The official source JPEG lacks an EOI marker.  YOLOv5's cache verifier
re-encoded a materialized hardlink, which also changed every link to the same
inode.  This script restores the byte-exact official original at the source
path, preserves the re-encoded bytes as forensic evidence, invalidates the
affected derived artifacts, and creates a v2 reviewed package whose training
copy differs from the official file only by an appended JPEG EOI marker.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "_staging" / "v8_open_water_public_candidates_round3" / "media" / "WMC_121112-M-JR941-004.jpg"
RECOVERY = ROOT / "datasets" / "_staging" / "v8_open_water_public_candidates_round3" / "media_recovery" / "WMC_121112-M-JR941-004.official_original_recovery_20260803.jpg"
V1_PACK = ROOT / "datasets" / "_staging" / "v8_open_water_public_reviewed_round3_v1"
V1_REPORT = ROOT / "reports" / "data_expansion_v8_review" / "open_water_public_candidates_round3_semantic_review_v1"
INVALID_VIEW = ROOT / "datasets" / "_generated" / "drowning_v8_minimal_additive_x16_round3"
INVALID_RUN = ROOT / "runs" / "drowning_v8_minimal_additive_training" / "x16_round3_seed0_yolov5s_ultralow"
V2_PACK = ROOT / "datasets" / "_staging" / "v8_open_water_public_reviewed_round3_v2"
V2_REPORT = ROOT / "reports" / "data_expansion_v8_review" / "open_water_public_candidates_round3_semantic_review_v2"
INCIDENT = ROOT / "reports" / "data_expansion_v8_review" / "open_water_public_candidates_round3_hardlink_incident"

RAW_SHA1 = "0251B9AEB475B4839A895189216B327E9F1AD286"
RAW_SHA256 = "3610CAB91F126E5CE46DA7747985543FD649342C04ABED55F9CD450D2C4C4896"
RAW_BYTES = 1_223_680
MUTATED_SHA256 = "6D8B9D60FEF89FCE4BB00841ACF92EE9AEF23073461AA4D6ABFB412FAAC19D6A"
MUTATED_BYTES = 1_627_982
WIDTH, HEIGHT = 1500, 1135
BOX = (0, 305, 960, 1135)


def digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest().upper()


def ensure_project_path(path: Path) -> None:
    resolved = path.resolve()
    if resolved != ROOT and ROOT.resolve() not in resolved.parents:
        raise RuntimeError(f"Path escapes project root: {resolved}")


def write_marker(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    for path in (SOURCE, RECOVERY, V1_PACK, V1_REPORT, INVALID_VIEW, INVALID_RUN):
        ensure_project_path(path)
    for path in (V2_PACK, V2_REPORT, INCIDENT):
        ensure_project_path(path)
        if path.exists():
            raise FileExistsError(f"Refusing existing repair output: {path}")

    if digest(RECOVERY, "sha1") != RAW_SHA1 or digest(RECOVERY) != RAW_SHA256:
        raise RuntimeError("Recovered official original hash mismatch")
    if RECOVERY.stat().st_size != RAW_BYTES:
        raise RuntimeError("Recovered official original byte-count mismatch")
    with Image.open(RECOVERY) as image:
        if image.size != (WIDTH, HEIGHT) or image.format != "JPEG":
            raise RuntimeError("Recovered official original image metadata mismatch")
    if digest(SOURCE) != MUTATED_SHA256 or SOURCE.stat().st_size != MUTATED_BYTES:
        raise RuntimeError("Current source is not the expected re-encoded incident file")

    INCIDENT.mkdir(parents=True)
    forensic_link = INCIDENT / "WMC_121112-M-JR941-004.yolov5_reencoded_hardlink.jpg"
    SOURCE.rename(forensic_link)
    shutil.copy2(RECOVERY, SOURCE)
    if digest(SOURCE) != RAW_SHA256 or SOURCE.stat().st_size != RAW_BYTES:
        raise RuntimeError("Source-path restoration failed")

    image_dir = V2_PACK / "images"
    label_dir = V2_PACK / "labels"
    overlay_dir = V2_REPORT / "overlays"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    overlay_dir.mkdir(parents=True)
    target_image = image_dir / "v8round3_WMC_121112-M-JR941-004.jpg"
    raw = RECOVERY.read_bytes()
    if raw.endswith(b"\xff\xd9"):
        raise RuntimeError("Expected official original without JPEG EOI marker")
    target_image.write_bytes(raw + b"\xff\xd9")
    target_label = label_dir / "v8round3_WMC_121112-M-JR941-004.txt"
    x1, y1, x2, y2 = BOX
    target_label.write_text(
        f"1 {((x1+x2)/2)/WIDTH:.8f} {((y1+y2)/2)/HEIGHT:.8f} {(x2-x1)/WIDTH:.8f} {(y2-y1)/HEIGHT:.8f}\n",
        encoding="utf-8",
    )
    derived_sha256 = digest(target_image)
    with Image.open(target_image).convert("RGB") as overlay:
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 40, 40), width=6)
        draw.text((5, y1 + 5), "passive_drowning", fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
        overlay.save(overlay_dir / "v8round3_WMC_121112-M-JR941-004.jpg", quality=95)

    invalidation = {
        "status": "INVALIDATED",
        "reason": "YOLOv5 JPEG cache repair re-encoded a hardlinked source image; do not use this artifact",
        "incident_report": str((INCIDENT / "summary.json").relative_to(ROOT)),
        "invalidated_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_marker(V1_PACK / "INVALIDATED_BY_HARDLINK_INCIDENT.json", invalidation)
    write_marker(V1_REPORT / "INVALIDATED_BY_HARDLINK_INCIDENT.json", invalidation)
    write_marker(INVALID_VIEW / "INVALIDATED_BY_HARDLINK_INCIDENT.json", invalidation)
    write_marker(INVALID_RUN / "INVALIDATED_BY_HARDLINK_INCIDENT.json", invalidation)

    v2_summary = {
        "status": "ROUND3_STRICT_REVIEW_V2_READY",
        "official_original": str(SOURCE.relative_to(ROOT)),
        "official_original_sha1": RAW_SHA1,
        "official_original_sha256": RAW_SHA256,
        "official_original_bytes": RAW_BYTES,
        "official_original_has_jpeg_eoi": False,
        "training_copy": str(target_image.relative_to(ROOT)),
        "training_copy_derivation": "byte-exact official original plus two-byte FF D9 JPEG EOI marker; no pixel re-encoding",
        "training_copy_sha256": derived_sha256,
        "training_copy_bytes": target_image.stat().st_size,
        "training_copy_has_jpeg_eoi": target_image.read_bytes()[-2:] == b"\xff\xd9",
        "label": str(target_label.relative_to(ROOT)),
        "label_sha256": digest(target_label),
        "class_id": 1,
        "class_name": "passive_drowning",
        "box_xyxy": list(BOX),
        "overlay": str((overlay_dir / "v8round3_WMC_121112-M-JR941-004.jpg").relative_to(ROOT)),
        "quarantined_source_ids": [
            "WMC_160531-N-ZZ999-001",
            "WMC_160829-N-QW941-196",
            "WMC_RNLI_Lifeguards_2",
            "WMC_unconscious_scuba_ascent",
        ],
        "automatic_labels": False,
    }
    write_marker(V2_REPORT / "summary.json", v2_summary)

    incident_summary = {
        "status": "REPAIRED_AND_INVALIDATED_AFFECTED_ARTIFACTS",
        "detected_local": "2026-08-03T16:43:00+08:00",
        "root_cause": "YOLOv5 cache validator repaired a missing JPEG EOI marker through a hardlink",
        "source_before": {"sha256": MUTATED_SHA256, "bytes": MUTATED_BYTES},
        "forensic_reencoded_file": str(forensic_link.relative_to(ROOT)),
        "source_after": {"sha1": digest(SOURCE, "sha1"), "sha256": digest(SOURCE), "bytes": SOURCE.stat().st_size},
        "recovery_file": str(RECOVERY.relative_to(ROOT)),
        "invalidated": [
            str(V1_PACK.relative_to(ROOT)),
            str(V1_REPORT.relative_to(ROOT)),
            str(INVALID_VIEW.relative_to(ROOT)),
            str(INVALID_RUN.relative_to(ROOT)),
        ],
        "replacement_review_pack": str(V2_PACK.relative_to(ROOT)),
        "replacement_report": str(V2_REPORT.relative_to(ROOT)),
        "training_completed_epochs_before_abort": 0,
        "protected_splits_accessed": False,
    }
    write_marker(INCIDENT / "summary.json", incident_summary)
    print(json.dumps(incident_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
