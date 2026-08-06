"""Build review sheets for all canonical medium-scale passive train examples.

This is a read-only semantic audit of unique physical training images.  It does
not alter labels or any split, and it does not read validation/test/locked data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PASSIVE_MANIFEST = (
    ROOT
    / "reports"
    / "drowning_v8_conservative_passive_scale_audit_v2"
    / "passive_instances.csv"
)
REPORT = ROOT / "reports" / "drowning_v8_medium_passive_semantic_review_v1"
PER_PAGE = 12
COLS = 3
THUMB_W = 512
THUMB_H = 288
CAPTION_H = 48


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def canonical_frame_key(path: str) -> str:
    stem = Path(path).stem
    stem = re.sub(r"__[0-9a-fA-F]{8,64}$", "", stem)
    stem = re.sub(r"\.rf\.[0-9a-fA-F]{16,64}$", "", stem)
    stem = re.sub(r"_rf_[0-9a-fA-F]{16,64}$", "", stem)
    return stem


def approximate_event_key(frame_key: str) -> str:
    if frame_key.startswith("yt-"):
        match = re.match(r"(yt-[^-]+)-\d+_jpg$", frame_key)
        return match.group(1) if match else frame_key
    prefix = "mibugi_drowning_detect_v6_2000__"
    if frame_key.startswith(prefix):
        rest = frame_key.split("__", 3)[-1]
        rest = re.sub(r"_mp4-\d+_jpg$", "_mp4", rest)
        rest = re.sub(r"_MOV-\d+_jpg$", "_MOV", rest)
        return f"mibugi:{rest}"
    return f"legacy:{frame_key}"


def overlay_thumb(row: dict[str, object]) -> Image.Image:
    image_path = Path(str(row["source_image"]))
    with Image.open(image_path).convert("RGB") as source:
        width, height = source.size
        x = float(row["x_center_norm"])
        y = float(row["y_center_norm"])
        box_w = float(row["width_norm"])
        box_h = float(row["height_norm"])
        left = (x - box_w / 2) * width
        top = (y - box_h / 2) * height
        right = (x + box_w / 2) * width
        bottom = (y + box_h / 2) * height
        draw = ImageDraw.Draw(source)
        line_width = max(2, round(min(width, height) / 160))
        draw.rectangle((left, top, right, bottom), outline=(255, 48, 48), width=line_width)
        source.thumbnail((THUMB_W, THUMB_H), Image.Resampling.LANCZOS)
        return source.copy()


def make_page(rows: list[dict[str, object]], page: int) -> Path:
    page_rows = (len(rows) + COLS - 1) // COLS
    canvas = Image.new(
        "RGB", (THUMB_W * COLS, (THUMB_H + CAPTION_H) * page_rows), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        thumb = overlay_thumb(row)
        left = (index % COLS) * THUMB_W
        top = (index // COLS) * (THUMB_H + CAPTION_H)
        canvas.paste(
            thumb,
            (left + (THUMB_W - thumb.width) // 2, top + (THUMB_H - thumb.height) // 2),
        )
        key = str(row["canonical_frame_key"])
        if len(key) > 63:
            key = key[:60] + "..."
        draw.text(
            (left + 5, top + THUMB_H + 4),
            f"{int(row['review_index']):03d} area={float(row['area_percent']):.2f}% {key}",
            fill="black",
            font=font,
        )
        draw.text(
            (left + 5, top + THUMB_H + 22),
            str(row["approximate_event_key"])[:72],
            fill="black",
            font=font,
        )
    target = REPORT / "contact_sheets" / f"medium_passive_page_{page:02d}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=94)
    return target


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing existing report: {REPORT}")
    REPORT.mkdir(parents=True)
    rows = [
        row
        for row in csv.DictReader(PASSIVE_MANIFEST.open(encoding="utf-8-sig"))
        if row["scale_bin"] == "medium_2_to_8pct"
    ]
    if len(rows) != 98:
        raise RuntimeError(f"Expected 98 medium passive rows, observed {len(rows)}")

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(canonical_frame_key(row["source_image"]), []).append(row)
    representatives: list[dict[str, object]] = []
    for review_index, (key, members) in enumerate(sorted(grouped.items()), 1):
        representative = dict(sorted(members, key=lambda item: item["source_image"])[0])
        image_path = Path(representative["source_image"])
        representative.update(
            {
                "review_index": review_index,
                "canonical_frame_key": key,
                "approximate_event_key": approximate_event_key(key),
                "augmentation_variants": len(members),
                "representative_image_sha256": sha256(image_path),
                "semantic_decision": "",
                "semantic_confidence": "",
                "review_note": "",
                "eligible_for_clean_train": False,
            }
        )
        representatives.append(representative)

    with (REPORT / "review_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(representatives[0]))
        writer.writeheader()
        writer.writerows(representatives)
    sheets = []
    for start in range(0, len(representatives), PER_PAGE):
        target = make_page(
            representatives[start : start + PER_PAGE], start // PER_PAGE + 1
        )
        sheets.append(str(target.relative_to(ROOT)))
    event_counts = Counter(
        str(row["approximate_event_key"]) for row in representatives
    )
    summary = {
        "status": "MEDIUM_PASSIVE_SEMANTIC_REVIEW_READY_UNDECIDED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_medium_instances": len(rows),
        "canonical_frame_keys": len(representatives),
        "augmentation_excess": len(rows) - len(representatives),
        "approximate_event_keys": len(event_counts),
        "largest_approximate_events": event_counts.most_common(12),
        "contact_sheets": sheets,
        "semantic_decisions_prepopulated": False,
        "training_data_modified": False,
        "protected_splits_accessed": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
