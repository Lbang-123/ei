"""Create manual box proposals for three sparse MI-364 rescue frames.

Boxes are deliberately human-authored from original-resolution frames.  This
artifact is for overlay QA only; it does not create a training-ready pack.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / "_staging" / "v8_cvan_mi364_original_candidates_v1" / "images"
REPORT = ROOT / "reports" / "data_expansion_v8_review" / "cvan_mi364_box_proposal_review_v1"

# Pixel coordinates on the verified 720x480 original frames.
# Class 1 = passive drowning victim; class 2 = active rescuer/swimmer.
PROPOSALS = {
    "CVAN_MI-364_t092.000.jpg": [
        (1, 440, 232, 664, 331, "motionless victim in thermal suit"),
        (2, 164, 112, 251, 234, "self-propelled rescuer approaching victim"),
    ],
    "CVAN_MI-364_t098.000.jpg": [
        (1, 354, 265, 524, 361, "motionless victim during rescue contact"),
        (2, 288, 222, 399, 345, "active rescuer making contact"),
    ],
    "CVAN_MI-364_t104.000.jpg": [
        (1, 301, 203, 719, 330, "supine motionless victim under tow"),
        (2, 188, 159, 415, 294, "active rescuer towing victim"),
    ],
}
COLORS = {1: (255, 64, 64), 2: (40, 200, 255)}
NAMES = {1: "passive_drowning", 2: "swimming_rescuer"}


def main() -> None:
    if REPORT.exists():
        raise FileExistsError("Refusing to overwrite box proposal review")
    overlays = REPORT / "overlays"
    overlays.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    for image_name, boxes in PROPOSALS.items():
        source = SOURCE / image_name
        if not source.is_file():
            raise FileNotFoundError(source)
        with Image.open(source).convert("RGB") as image:
            if image.size != (720, 480):
                raise RuntimeError(f"Unexpected frame size for {image_name}: {image.size}")
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default()
            for class_id, x1, y1, x2, y2, note in boxes:
                if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                    raise RuntimeError(f"Invalid box in {image_name}")
                color = COLORS[class_id]
                draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
                label = f"{class_id} {NAMES[class_id]}"
                text_box = draw.textbbox((x1, y1), label, font=font)
                draw.rectangle(text_box, fill=color)
                draw.text((x1, y1), label, fill="black", font=font)
                width = x2 - x1
                height = y2 - y1
                rows.append(
                    {
                        "image": image_name,
                        "class_id": class_id,
                        "class_name": NAMES[class_id],
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "x_center_norm": ((x1 + x2) / 2) / image.width,
                        "y_center_norm": ((y1 + y2) / 2) / image.height,
                        "width_norm": width / image.width,
                        "height_norm": height / image.height,
                        "area_percent": 100 * width * height / (image.width * image.height),
                        "scale_bin": (
                            "small_0.5_to_2pct"
                            if width * height / (image.width * image.height) < 0.02
                            else "medium_2_to_8pct"
                            if width * height / (image.width * image.height) < 0.08
                            else "large_8_to_20pct"
                            if width * height / (image.width * image.height) < 0.20
                            else "xlarge_ge_20pct"
                        ),
                        "semantic_note": note,
                        "overlay_review_decision": "",
                    }
                )
            image.save(overlays / image_name, quality=96)

    with (REPORT / "box_proposals.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "CVAN_MI364_BOX_PROPOSALS_READY_FOR_OVERLAY_QA_NOT_TRAINING_READY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frames": len(PROPOSALS),
        "boxes": len(rows),
        "passive_boxes": sum(row["class_id"] == 1 for row in rows),
        "swimming_rescuer_boxes": sum(row["class_id"] == 2 for row in rows),
        "passive_area_percent": [row["area_percent"] for row in rows if row["class_id"] == 1],
        "automatic_labels": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
