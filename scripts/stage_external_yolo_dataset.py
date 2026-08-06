#!/usr/bin/env python3
"""Stage a licensed YOLO dataset without modifying the canonical dataset.

The script validates annotations, applies an explicit class mapping, blocks exact
duplicates, and sends ambiguous or perceptually similar images to a review queue.
Only rows marked ``accepted`` are materialized as remapped YOLO labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=ROOT / "data" / "external_class_map_roboflow.json")
    parser.add_argument("--canonical", type=Path, default=ROOT / "datasets" / "drowning_clean")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "staging" / "external_review")
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--license", required=True, dest="license_name")
    parser.add_argument("--near-duplicate-distance", type=int, default=2)
    parser.add_argument("--sheet-items", type=int, default=80)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    value = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            value = (value << 1) | int(pixels[row + x] > pixels[row + x + 1])
    return value


def load_yaml(source_root: Path) -> tuple[Path, dict]:
    candidates = [source_root / "data.yaml", source_root / "dataset.yaml"]
    candidates.extend(sorted(source_root.glob("*.y*ml")))
    for path in candidates:
        if path.is_file():
            return path, yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raise FileNotFoundError(f"No data.yaml/dataset.yaml found in {source_root}")


def class_names(raw: object) -> dict[int, str]:
    if isinstance(raw, list):
        return {index: str(name) for index, name in enumerate(raw)}
    if isinstance(raw, dict):
        return {int(index): str(name) for index, name in raw.items()}
    raise ValueError("Dataset YAML must contain class names as a list or mapping")


def split_image_dirs(yaml_path: Path, config: dict) -> list[tuple[str, Path]]:
    base = Path(config.get("path", yaml_path.parent))
    if not base.is_absolute():
        base = (yaml_path.parent / base).resolve()
    found = []
    for split in ("train", "val", "valid", "test"):
        raw = config.get(split)
        if not raw:
            continue
        values = raw if isinstance(raw, list) else [raw]
        for value in values:
            raw_path = str(value).replace("\\", "/")
            path = Path(raw_path)
            if not path.is_absolute():
                path = (base / path).resolve()
            # Roboflow exports commonly use ``../train/images`` even though
            # data.yaml is stored beside the train directory. Prefer the
            # literal YAML resolution, but recover that export convention
            # when the literal path does not exist.
            if not path.exists() and raw_path.startswith("../"):
                fallback = (yaml_path.parent / raw_path[3:]).resolve()
                if fallback.exists():
                    path = fallback
            found.append(("val" if split == "valid" else split, path))
    if not found:
        raise ValueError("No train/val/test image paths found in dataset YAML")
    return found


def label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.with_suffix(".txt").name


def parse_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    boxes, errors = [], []
    if not path.is_file():
        return boxes, ["missing_label"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"bad_field_count_l{line_number}")
            continue
        try:
            class_id = int(parts[0])
            x, y, width, height = map(float, parts[1:])
        except ValueError:
            errors.append(f"non_numeric_l{line_number}")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            errors.append(f"invalid_box_l{line_number}")
            continue
        if x - width / 2 < -1e-4 or x + width / 2 > 1.0001 or y - height / 2 < -1e-4 or y + height / 2 > 1.0001:
            errors.append(f"box_outside_image_l{line_number}")
        boxes.append((class_id, x, y, width, height))
    return boxes, errors


def safe_stem(source_name: str, split: str, image_path: Path) -> str:
    prefix = re.sub(r"[^a-z0-9]+", "_", source_name.lower()).strip("_")
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", image_path.stem).strip("_")
    token = hashlib.sha1(str(image_path).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}__{split}__{stem}__{token}"


def source_group(image_path: Path) -> str:
    stem = re.sub(r"\.rf\.[0-9a-f]{16,}$", "", image_path.stem, flags=re.IGNORECASE)
    stem = re.sub(r"_(?:jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)
    group = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    group = re.sub(r"((?:_mp4|_mov))_\d{1,6}$", r"\1", group)
    group = re.sub(r"(_wa)\d{3,6}$", r"\1", group)
    group = re.sub(r"(_\d{6})_\d{1,3}$", r"\1", group)
    session_patterns = (
        (r"^img_(\d{8}).*$", r"img_\1"),
        (r"^output\d+(?:_\d+)?$", "output"),
        (r"^images_?\d+.*$", "images"),
        (r"^screenshot_(\d{4}_\d{2}_\d{2}).*$", r"screenshot_\1"),
        (r"^screenshot_?\d+.*$", "screenshot"),
        (r"^qq_.*$", "qq"),
        (r"^youtube_?\d+.*$", "youtube"),
        (r"^whatsapp_video_(\d{4}_\d{2}_\d{2})_at_(\d{1,2})_(\d{2}).*$", r"whatsapp_video_\1_at_\2_\3"),
        (r"^video_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}).*$", r"video_\1"),
    )
    for pattern, replacement in session_patterns:
        if re.match(pattern, group):
            group = re.sub(pattern, replacement, group)
            break
    return group or image_path.stem.lower()


def canonical_hashes(canonical: Path) -> tuple[dict[str, str], list[tuple[int, str]]]:
    exact, perceptual = {}, []
    image_root = canonical / "images"
    for path in sorted(image_root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(canonical).as_posix()
        try:
            exact[sha256(path)] = relative
            perceptual.append((dhash(path), relative))
        except Exception:
            continue
    return exact, perceptual


def write_review_sheet(rows: list[dict[str, str]], output: Path, limit: int) -> None:
    rows = [row for row in rows if row["status"] == "review"][:limit]
    if not rows:
        return
    thumb_w, thumb_h, caption_h, columns = 240, 150, 52, 4
    count = len(rows)
    canvas = Image.new("RGB", (columns * thumb_w, ((count + columns - 1) // columns) * (thumb_h + caption_h)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + caption_h)
        try:
            with Image.open(row["staged_image"]) as image:
                image = image.convert("RGB")
                image.thumbnail((thumb_w, thumb_h))
                canvas.paste(image, (x + (thumb_w - image.width) // 2, y + (thumb_h - image.height) // 2))
        except Exception:
            pass
        caption = f"{row['original_split']} | {row['reason'][:55]}"
        draw.text((x + 3, y + thumb_h + 3), caption, fill="black", font=font)
    canvas.save(output, quality=92)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}. Choose a new staging directory.")
    output.mkdir(parents=True, exist_ok=True)

    yaml_path, dataset_config = load_yaml(source_root)
    names = class_names(dataset_config.get("names"))
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    rules = {name.casefold(): rule for name, rule in mapping["classes"].items()}
    target_classes = mapping["target_classes"]
    unknown = sorted({name for name in names.values() if name.casefold() not in rules})
    if unknown:
        raise ValueError(f"No mapping rule for source classes: {unknown}")

    exact_known, perceptual_known = canonical_hashes(args.canonical.resolve())
    seen_exact: dict[str, str] = {}
    seen_perceptual: list[tuple[int, str]] = []
    rows: list[dict[str, str]] = []

    for split, image_dir in split_image_dirs(yaml_path, dataset_config):
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory from YAML does not exist: {image_dir}")
        for image_path in sorted(image_dir.rglob("*")):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = label_path_for(image_path)
            boxes, errors = parse_label(label_path)
            digest = sha256(image_path)
            image_dhash = dhash(image_path)
            source_classes = sorted({names.get(box[0], f"UNKNOWN_{box[0]}") for box in boxes})
            class_rules = [rules.get(name.casefold()) for name in source_classes]

            status, reason = "accepted", "mapped_and_valid"
            duplicate_of = exact_known.get(digest) or seen_exact.get(digest, "")
            near_duplicate_of = ""
            if duplicate_of:
                status, reason = "excluded", "exact_duplicate"
            elif errors:
                status, reason = "review", ";".join(errors)
            elif not boxes:
                status, reason = "review", "empty_annotation"
            elif any(rule is None for rule in class_rules):
                status, reason = "review", "unknown_class_id"
            elif any(rule["action"] == "review" for rule in class_rules):
                status, reason = "review", "ambiguous_source_class"
            elif all(rule["action"] == "exclude" for rule in class_rules):
                status, reason = "excluded", "out_of_scope_class"
            elif any(rule["action"] == "exclude" for rule in class_rules):
                status, reason = "review", "mixed_in_scope_and_excluded_classes"
            else:
                for known_hash, known_path in perceptual_known + seen_perceptual:
                    if (image_dhash ^ known_hash).bit_count() <= args.near_duplicate_distance:
                        near_duplicate_of = known_path
                        status, reason = "review", "possible_near_duplicate"
                        break

            staged_image = ""
            staged_label = ""
            if status in {"accepted", "review"}:
                stage_group = "accepted" if status == "accepted" else "review"
                stem = safe_stem(args.source_name, split, image_path)
                image_out = output / stage_group / split / "images" / f"{stem}{image_path.suffix.lower()}"
                label_out = output / stage_group / split / "labels" / f"{stem}.txt"
                image_out.parent.mkdir(parents=True, exist_ok=True)
                label_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, image_out)
                if label_path.is_file():
                    shutil.copy2(label_path, label_out)
                else:
                    label_out.write_text("", encoding="utf-8")
                staged_image, staged_label = str(image_out), str(label_out)
                if status == "accepted":
                    remapped = []
                    for class_id, x, y, width, height in boxes:
                        rule = rules[names[class_id].casefold()]
                        target_id = target_classes[rule["target"]]
                        remapped.append(f"{target_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}")
                    label_out.write_text("\n".join(remapped) + "\n", encoding="utf-8")

            relative_source = image_path.relative_to(source_root).as_posix()
            row = {
                "status": status,
                "reason": reason,
                "source_name": args.source_name,
                "source_url": args.source_url,
                "license": args.license_name,
                "original_split": split,
                "original_image": relative_source,
                "original_label": label_path.relative_to(source_root).as_posix() if label_path.is_relative_to(source_root) else str(label_path),
                "source_group": source_group(image_path),
                "source_classes": "|".join(source_classes),
                "box_count": str(len(boxes)),
                "sha256": digest,
                "dhash": f"{image_dhash:016x}",
                "duplicate_of": duplicate_of,
                "near_duplicate_of": near_duplicate_of,
                "staged_image": staged_image,
                "staged_label": staged_label,
                "manual_decision": "",
                "reviewer_note": "",
            }
            rows.append(row)
            seen_exact[digest] = relative_source
            seen_perceptual.append((image_dhash, relative_source))

    manifest = output / "staging_manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    counts = Counter(row["status"] for row in rows)
    reasons = Counter(row["reason"] for row in rows)
    summary = {
        "source_name": args.source_name,
        "source_url": args.source_url,
        "license": args.license_name,
        "images_total": len(rows),
        "status_counts": dict(counts),
        "reason_counts": dict(reasons),
        "canonical_dataset_modified": False,
        "manifest": manifest.name,
    }
    (output / "staging_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_review_sheet(rows, output / "review_contact_sheet.jpg", args.sheet_items)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
