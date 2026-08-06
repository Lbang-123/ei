"""Freeze the strict semantic review of five round-3 open-water stills.

Only the single independently agreed passive-drowning positive is annotated.
All ambiguous items remain in quarantine and are never emitted as unlabeled
hard negatives.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "_staging" / "v8_open_water_public_candidates_round3"
SOURCE_MANIFEST = ROOT / "reports" / "data_expansion_v8_review" / "open_water_public_candidates_round3" / "source_manifest.csv"
OUTPUT = ROOT / "datasets" / "_staging" / "v8_open_water_public_reviewed_round3_v1"
REPORT = ROOT / "reports" / "data_expansion_v8_review" / "open_water_public_candidates_round3_semantic_review_v1"

DECISIONS = {
    "WMC_121112-M-JR941-004": {
        "route": "include_passive_drowning",
        "reason": "front subject is supine, head tilted back, and visibly towed without active swimming motion",
        "box_xyxy": [0, 305, 960, 1135],
        "expected_sha256": "3610CAB91F126E5CE46DA7747985543FD649342C04ABED55F9CD450D2C4C4896",
        "expected_size": [1500, 1135],
    },
    "WMC_160531-N-ZZ999-001": {
        "route": "quarantine",
        "reason": "captioned casualty is only an indistinct edge fragment; no reliable human box",
    },
    "WMC_160829-N-QW941-196": {
        "route": "quarantine",
        "reason": "casualty cannot be separated reliably from rescue basket, lines, floats, and rescuers",
    },
    "WMC_RNLI_Lifeguards_2": {
        "route": "quarantine",
        "reason": "source describes unconscious-person recovery but the occluded person cannot be boxed; unsafe as an empty hard negative",
    },
    "WMC_unconscious_scuba_ascent": {
        "route": "quarantine",
        "reason": "two-panel montage with repeated, heavily overlapping divers and ambiguous passive extent",
    },
}


def sha256(path: Path) -> str:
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


def main() -> None:
    for path in (OUTPUT, REPORT):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    if not SOURCE_MANIFEST.is_file():
        raise RuntimeError(f"Missing source manifest: {SOURCE_MANIFEST}")

    with SOURCE_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        downloaded = {
            row["source_id"]: row
            for row in csv.DictReader(handle)
            if row["status"].startswith("downloaded")
        }
    if set(downloaded) != set(DECISIONS):
        raise RuntimeError("Downloaded source IDs do not match the frozen review decisions")

    (OUTPUT / "images").mkdir(parents=True)
    (OUTPUT / "labels").mkdir(parents=True)
    (REPORT / "overlays").mkdir(parents=True)

    review_rows: list[dict[str, object]] = []
    annotation_rows: list[dict[str, object]] = []
    materialization: dict[str, int] = {}
    for source_id, decision in DECISIONS.items():
        row = downloaded[source_id]
        source_image = ROOT / row["local_media"]
        if not source_image.is_file():
            raise RuntimeError(f"Missing downloaded original: {source_image}")
        image_hash = sha256(source_image)
        with Image.open(source_image) as image:
            width, height = image.size
        if image_hash != row["sha256"].upper():
            raise RuntimeError(f"Manifest hash mismatch: {source_id}")
        if [width, height] != [int(row["actual_width"]), int(row["actual_height"])]:
            raise RuntimeError(f"Manifest dimension mismatch: {source_id}")

        review_record: dict[str, object] = {
            "source_id": source_id,
            "route": decision["route"],
            "reason": decision["reason"],
            "source_group": row["source_group"],
            "source_page_url": row["source_page_url"],
            "direct_original_url": row["direct_original_url"],
            "media_request_url": row["media_request_url"],
            "license_short_name": row["license_short_name"],
            "license_url": row["license_url"],
            "artist": row["artist"],
            "credit": row["credit"],
            "caption_from_source": row["caption_from_source"],
            "image_sha256": image_hash,
            "width": width,
            "height": height,
            "automatic_labeling": False,
            "review_policy": "two independent visual reviews plus conservative adjudication",
        }

        if decision["route"] == "include_passive_drowning":
            if image_hash != decision["expected_sha256"]:
                raise RuntimeError(f"Frozen positive hash mismatch: {source_id}")
            if [width, height] != decision["expected_size"]:
                raise RuntimeError(f"Frozen positive size mismatch: {source_id}")
            x1, y1, x2, y2 = decision["box_xyxy"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise RuntimeError(f"Invalid frozen box: {source_id}")
            stem = f"v8round3_{source_id}"
            target_image = OUTPUT / "images" / f"{stem}{source_image.suffix.lower()}"
            target_label = OUTPUT / "labels" / f"{stem}.txt"
            method = hardlink_or_copy(source_image, target_image)
            materialization[method] = materialization.get(method, 0) + 1
            xc = ((x1 + x2) / 2) / width
            yc = ((y1 + y2) / 2) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            target_label.write_text(
                f"1 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}\n", encoding="utf-8"
            )
            with Image.open(source_image).convert("RGB") as overlay:
                draw = ImageDraw.Draw(overlay)
                line_width = max(4, round(min(width, height) / 180))
                draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 40, 40), width=line_width)
                draw.text((max(4, x1 + 5), max(4, y1 + 5)), "passive_drowning", fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
                overlay_path = REPORT / "overlays" / f"{stem}.jpg"
                overlay.save(overlay_path, quality=95)
            review_record.update(
                {
                    "box_xyxy": json.dumps([x1, y1, x2, y2]),
                    "class_id": 1,
                    "output_image": str(target_image.relative_to(ROOT)),
                    "output_label": str(target_label.relative_to(ROOT)),
                    "overlay": str(overlay_path.relative_to(ROOT)),
                }
            )
            annotation_rows.append(
                {
                    **review_record,
                    "label_sha256": sha256(target_label),
                    "materialization": method,
                }
            )
        review_rows.append(review_record)

    fields = sorted({key for row in review_rows for key in row})
    with (REPORT / "semantic_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(review_rows)
    annotation_fields = sorted({key for row in annotation_rows for key in row})
    with (REPORT / "annotation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=annotation_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(annotation_rows)

    summary = {
        "status": "ROUND3_STRICT_REVIEW_FROZEN",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reviewed": len(review_rows),
        "included_passive_images": len(annotation_rows),
        "included_passive_instances": len(annotation_rows),
        "quarantined": sum(row["route"] == "quarantine" for row in review_rows),
        "safe_hard_negatives": 0,
        "class_id": {"passive_drowning": 1},
        "materialization": materialization,
        "output_dataset": str(OUTPUT.relative_to(ROOT)),
        "semantic_review": str((REPORT / "semantic_review.csv").relative_to(ROOT)),
        "annotation_manifest": str((REPORT / "annotation_manifest.csv").relative_to(ROOT)),
        "source_manifest": str(SOURCE_MANIFEST.relative_to(ROOT)),
        "automatic_labels": False,
        "existing_training_data_modified": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
