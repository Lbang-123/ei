#!/usr/bin/env python3
"""Stage defensible, real-image candidates from the SPT COCO export.

The script does not relabel SPT's coarse ``Drowning`` class as active or
passive drowning.  It creates a reproducible review manifest and a filtered
COCO file while retaining the original source annotations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXCLUDED_NAME_PATTERN = re.compile(
    r"shutterstock|dreamstime|getty|istock|alamy|depositphotos|stock|youtube",
    re.IGNORECASE,
)
USEFUL_CLASSES = {"Drowning", "Swimming", "underwater_swimmers"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--group-cap", type=int, default=5)
    return parser.parse_args()


def strip_roboflow_suffix(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"\.rf\.[A-Za-z0-9]+$", "", stem)
    return re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.IGNORECASE)


def source_group(filename: str) -> str:
    stem = strip_roboflow_suffix(filename)
    stem = re.sub(r"(?:_mp4)+[-_]\d+$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"(?:_mov|_avi)[-_]\d+$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"([-_]mp4)?[-_]\d+[-_]$", r"\1", stem, flags=re.IGNORECASE)
    return stem


def frame_number(filename: str) -> int | None:
    stem = strip_roboflow_suffix(filename)
    match = re.search(r"[-_](\d+)[-_]?$", stem)
    return int(match.group(1)) if match else None


def dhash(path: Path) -> str:
    with Image.open(path) as image:
        image = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(image.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            value = (value << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return f"{value:016x}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def existing_hashes(root: Path | None) -> set[str]:
    if not root or not root.exists():
        return set()
    hashes: set[str] = set()
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                hashes.add(dhash(path))
            except OSError:
                continue
    return hashes


def evenly_spaced(rows: list[dict], limit: int) -> set[int]:
    if len(rows) <= limit:
        return {row["image_id"] for row in rows}
    ordered = sorted(
        rows,
        key=lambda row: (
            frame_number(row["file_name"]) is None,
            frame_number(row["file_name"]) or 0,
            row["file_name"],
        ),
    )
    indices = {round(i * (len(ordered) - 1) / (limit - 1)) for i in range(limit)}
    return {ordered[index]["image_id"] for index in indices}


def main() -> None:
    args = parse_args()
    if args.group_cap < 2:
        raise SystemExit("--group-cap must be at least 2")

    annotation_path = args.source / "_annotations.coco.json"
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    category_name = {category["id"]: category["name"] for category in coco["categories"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)

    old_hashes = existing_hashes(args.existing)
    seen_sha: set[str] = set()
    seen_dhash: set[str] = set()
    groups: dict[str, list[dict]] = defaultdict(list)
    rows: list[dict] = []

    for image in sorted(coco["images"], key=lambda item: item["file_name"]):
        path = args.source / image["file_name"]
        classes = sorted(
            {category_name[item["category_id"]] for item in annotations_by_image[image["id"]]}
        )
        row = {
            "image_id": image["id"],
            "file_name": image["file_name"],
            "source_group": source_group(image["file_name"]),
            "classes": ";".join(classes),
            "sha256": "",
            "dhash": "",
            "decision": "candidate",
            "reason": "",
        }
        try:
            row["sha256"] = sha256(path)
            row["dhash"] = dhash(path)
        except (OSError, ValueError) as error:
            row["decision"] = "exclude"
            row["reason"] = f"unreadable:{type(error).__name__}"
            rows.append(row)
            continue

        if not USEFUL_CLASSES.intersection(classes):
            row["decision"] = "exclude"
            row["reason"] = "no_useful_water_class"
        elif EXCLUDED_NAME_PATTERN.search(image["file_name"]):
            row["decision"] = "exclude"
            row["reason"] = "stock_or_youtube_name"
        elif row["sha256"] in seen_sha:
            row["decision"] = "exclude"
            row["reason"] = "exact_duplicate"
        elif row["dhash"] in seen_dhash:
            row["decision"] = "exclude"
            row["reason"] = "same_dhash_duplicate"
        elif row["dhash"] in old_hashes:
            row["decision"] = "exclude"
            row["reason"] = "overlap_with_existing_2k"
        else:
            seen_sha.add(row["sha256"])
            seen_dhash.add(row["dhash"])
            groups[row["source_group"]].append(row)
        rows.append(row)

    retained_by_cap: set[int] = set()
    for group_rows in groups.values():
        retained_by_cap.update(evenly_spaced(group_rows, args.group_cap))
    for row in rows:
        if row["decision"] == "candidate" and row["image_id"] not in retained_by_cap:
            row["decision"] = "exclude"
            row["reason"] = f"source_group_cap_{args.group_cap}"
        elif row["decision"] == "candidate":
            row["decision"] = "review"
            row["reason"] = "coarse_labels_require_review"

    selected_ids = {row["image_id"] for row in rows if row["decision"] == "review"}
    filtered = dict(coco)
    filtered["images"] = [image for image in coco["images"] if image["id"] in selected_ids]
    filtered["annotations"] = [
        annotation for annotation in coco["annotations"] if annotation["image_id"] in selected_ids
    ]

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "annotations.review.coco.json").write_text(
        json.dumps(filtered, ensure_ascii=False), encoding="utf-8"
    )
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    reason_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        reason_counts[row["reason"]] += 1
    summary = {
        "source_images": len(coco["images"]),
        "source_annotations": len(coco["annotations"]),
        "existing_dhashes": len(old_hashes),
        "group_cap": args.group_cap,
        "review_candidates": len(selected_ids),
        "candidate_source_groups": len({row["source_group"] for row in rows if row["decision"] == "review"}),
        "reason_counts": dict(sorted(reason_counts.items())),
        "note": "Drowning labels remain coarse and must be reviewed before active/passive mapping.",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
