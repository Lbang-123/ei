#!/usr/bin/env python3
"""Map SPT review candidates to higher-resolution Alanoud lineage copies."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--spt-root", type=Path, required=True)
    parser.add_argument("--alanoud-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def normalized_name(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"\.rf\.[A-Za-z0-9]+$", "", stem)
    stem = re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.IGNORECASE)
    return stem.lower()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        image = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(image.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def label_for(image: Path) -> Path:
    parts = list(image.parts)
    parts[-2] = "labels"
    return Path(*parts).with_suffix(".txt")


def main() -> None:
    args = parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["decision"] == "review"]

    alanoud_by_name: dict[str, list[Path]] = defaultdict(list)
    for image in args.alanoud_root.rglob("*"):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS and image.parent.name == "images":
            alanoud_by_name[normalized_name(image.name)].append(image)

    hash_cache: dict[Path, int] = {}

    def cached_hash(path: Path) -> int:
        if path not in hash_cache:
            hash_cache[path] = dhash(path)
        return hash_cache[path]

    output_rows = []
    for row in rows:
        spt_image = args.spt_root / row["file_name"]
        candidates = alanoud_by_name.get(normalized_name(row["file_name"]), [])
        best_path: Path | None = None
        best_distance: int | None = None
        source_hash = cached_hash(spt_image)
        for candidate in candidates:
            distance = (source_hash ^ cached_hash(candidate)).bit_count()
            if best_distance is None or distance < best_distance:
                best_path, best_distance = candidate, distance
        if best_path is None:
            status = "no_name_match"
            highres_label = ""
        elif best_distance <= 6:
            status = "high_confidence_match"
            highres_label = str(label_for(best_path).resolve())
        elif best_distance <= 10:
            status = "review_match"
            highres_label = str(label_for(best_path).resolve())
        else:
            status = "name_only_ambiguous"
            highres_label = str(label_for(best_path).resolve())
        output_rows.append(
            {
                "image_id": row["image_id"],
                "source_group": row["source_group"],
                "classes": row["classes"],
                "spt_image": str(spt_image.resolve()),
                "alanoud_image": str(best_path.resolve()) if best_path else "",
                "alanoud_label": highres_label,
                "dhash_distance": "" if best_distance is None else best_distance,
                "match_status": status,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    counts = Counter(row["match_status"] for row in output_rows)
    summary = {
        "spt_review_candidates": len(output_rows),
        "alanoud_images_indexed": sum(len(paths) for paths in alanoud_by_name.values()),
        "match_status": dict(counts),
        "safe_automatic_replacements": counts["high_confidence_match"],
        "note": "Replacement improves resolution only and must not increase independent sample count.",
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
