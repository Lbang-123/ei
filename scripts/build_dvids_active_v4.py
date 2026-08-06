#!/usr/bin/env python3
"""Build a leakage-safe v4 dataset from reviewed public-domain DVIDS clips."""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets" / "drowning_2k_plus_wang_quality_v3"
FRAMES = ROOT / "datasets" / "_staging" / "dvids_active_v4" / "frames"
PRELABELS = ROOT / "reports" / "dvids_active_v4" / "v3_prelabels" / "labels"
OUTPUT = ROOT / "datasets" / "drowning_2k_plus_dvids_active_v4"
DATA_YAML = ROOT / "data" / "drowning_2k_plus_dvids_active_v4.yaml"
NEAR_THRESHOLD = 6


@dataclass(frozen=True)
class SourceSpec:
    stem: str
    dvids_id: int
    title: str
    page_url: str
    media_url: str
    segment_start_s: float
    selected_ranges: tuple[tuple[int, int], ...]
    max_selected: int
    explicit_active_prediction: bool = False

    def includes(self, index: int) -> bool:
        return any(first <= index <= last for first, last in self.selected_ranges)


SOURCES = (
    SourceSpec(
        stem="DOD_107705947",
        dvids_id=741392,
        title="Conduct Buddy Assist – Active Drowning Victim",
        page_url=(
            "https://www.dvidshub.net/video/741392/"
            "swim-survival-skills-training-s3t-conduct-buddy-assist-active-drowning-victim"
        ),
        media_url=(
            "https://d34w7g4gy10iej.cloudfront.net/video/2003/DOD_107705947/"
            "DOD_107705947-1024x576-1769k.mp4"
        ),
        segment_start_s=18.5,
        selected_ranges=((1, 23),),
        max_selected=18,
        explicit_active_prediction=True,
    ),
    SourceSpec(
        stem="DOD_107731131",
        dvids_id=743315,
        title="Distress Swimmers Assist (#7)",
        page_url=(
            "https://www.dvidshub.net/video/743315/"
            "swim-survival-skills-training-s3t-distress-swimmers-assist-7"
        ),
        media_url=(
            "https://d34w7g4gy10iej.cloudfront.net/video/2003/DOD_107731131/"
            "DOD_107731131-1024x576-1769k.mp4"
        ),
        segment_start_s=6.0,
        selected_ranges=((1, 22),),
        max_selected=18,
    ),
    SourceSpec(
        stem="DOD_107713041",
        dvids_id=742009,
        title="Wrist Grip Escape",
        page_url=(
            "https://www.dvidshub.net/video/742009/"
            "swim-survival-skills-training-s3t-wrist-grip-escape"
        ),
        media_url=(
            "https://d34w7g4gy10iej.cloudfront.net/video/2003/DOD_107713041/"
            "DOD_107713041-1024x576-1769k.mp4"
        ),
        segment_start_s=4.0,
        selected_ranges=((3, 10), (41, 61)),
        max_selected=20,
    ),
    SourceSpec(
        stem="DOD_107731156",
        dvids_id=743325,
        title="Two Hand Block",
        page_url=(
            "https://www.dvidshub.net/video/743325/"
            "swim-survival-skills-training-s3t-two-hand-block"
        ),
        media_url=(
            "https://d34w7g4gy10iej.cloudfront.net/video/2003/DOD_107731156/"
            "DOD_107731156-1024x576-1769k.mp4"
        ),
        segment_start_s=3.5,
        selected_ranges=((1, 18),),
        max_selected=15,
    ),
    SourceSpec(
        stem="DOD_107731159",
        dvids_id=743326,
        title="One Hand Block",
        page_url=(
            "https://www.dvidshub.net/video/743326/"
            "swim-survival-skills-training-s3t-one-hand-block"
        ),
        media_url=(
            "https://d34w7g4gy10iej.cloudfront.net/video/2003/DOD_107731159/"
            "DOD_107731159-1024x576-1769k.mp4"
        ),
        segment_start_s=3.5,
        selected_ranges=((1, 21),),
        max_selected=15,
    ),
)


@dataclass(frozen=True)
class Box:
    cls: int
    xc: float
    yc: float
    width: float
    height: float
    confidence: float

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (
            self.xc - self.width / 2,
            self.yc - self.height / 2,
            self.xc + self.width / 2,
            self.yc + self.height / 2,
        )


@dataclass
class Candidate:
    spec: SourceSpec
    index: int
    source_path: Path
    image: Image.Image
    crop: tuple[int, int, int, int]
    labels: list[Box]
    dhash: int
    minimum_base_distance: int


def difference_hash(image: Image.Image) -> int:
    grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(
                pixels[offset + column] > pixels[offset + column + 1]
            )
    return value


def iou(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first.xyxy
    bx1, by1, bx2, by2 = second.xyxy
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = first.area + second.area - intersection
    return intersection / union if union > 0 else 0.0


def read_predictions(path: Path) -> list[Box]:
    result = []
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        result.append(
            Box(
                cls=int(fields[0]),
                xc=float(fields[1]),
                yc=float(fields[2]),
                width=float(fields[3]),
                height=float(fields[4]),
                confidence=float(fields[5]),
            )
        )
    return result


def class_agnostic_nms(boxes: list[Box]) -> list[Box]:
    accepted: list[Box] = []
    for box in sorted(boxes, key=lambda item: item.confidence, reverse=True):
        if box.area < 0.002 or box.area > 0.8:
            continue
        if any(iou(box, kept) >= 0.55 for kept in accepted):
            continue
        accepted.append(box)
    return accepted


def choose_people(spec: SourceSpec, raw: list[Box]) -> tuple[Box, Box | None] | None:
    if spec.explicit_active_prediction:
        active = [box for box in raw if box.cls == 0]
        if not active:
            return None
        return max(active, key=lambda item: item.confidence), None
    consolidated = class_agnostic_nms(raw)
    people = sorted(consolidated, key=lambda item: item.area, reverse=True)[:2]
    if not people:
        return None
    people.sort(key=lambda item: item.xc)
    active = people[0]
    rescuer = people[1] if len(people) > 1 and iou(people[0], people[1]) < 0.45 else None
    return active, rescuer


def crop_geometry(active: Box, width: int, height: int) -> tuple[int, int, int, int]:
    crop_width = min(1.0, max(0.35, active.width * 3.5))
    crop_height = min(1.0, max(0.45, active.height * 3.0))
    left = min(max(active.xc - crop_width / 2, 0.0), 1.0 - crop_width)
    top = min(max(active.yc - crop_height / 2, 0.0), 1.0 - crop_height)
    right = left + crop_width
    bottom = top + crop_height
    return (
        int(round(left * width)),
        int(round(top * height)),
        int(round(right * width)),
        int(round(bottom * height)),
    )


def transform_box(box: Box, crop: tuple[int, int, int, int], width: int, height: int, cls: int) -> Box | None:
    left, top, right, bottom = crop
    crop_width, crop_height = right - left, bottom - top
    x1, y1, x2, y2 = box.xyxy
    x1, x2 = x1 * width, x2 * width
    y1, y2 = y1 * height, y2 * height
    clipped = (
        max(left, x1),
        max(top, y1),
        min(right, x2),
        min(bottom, y2),
    )
    clipped_area = max(0.0, clipped[2] - clipped[0]) * max(0.0, clipped[3] - clipped[1])
    original_area = max(1.0, (x2 - x1) * (y2 - y1))
    if clipped_area / original_area < 0.65:
        return None
    return Box(
        cls=cls,
        xc=((clipped[0] + clipped[2]) / 2 - left) / crop_width,
        yc=((clipped[1] + clipped[3]) / 2 - top) / crop_height,
        width=(clipped[2] - clipped[0]) / crop_width,
        height=(clipped[3] - clipped[1]) / crop_height,
        confidence=box.confidence,
    )


def base_hashes() -> list[int]:
    result = []
    for path in sorted((BASE / "images").rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        with Image.open(path) as image:
            result.append(difference_hash(image))
    return result


def build_candidates(reference_hashes: list[int]) -> list[Candidate]:
    candidates = []
    for spec in SOURCES:
        for source_path in sorted(FRAMES.glob(f"{spec.stem}_*.jpg")):
            index = int(source_path.stem.rsplit("_", 1)[1])
            if not spec.includes(index):
                continue
            raw = read_predictions(PRELABELS / f"{source_path.stem}.txt")
            chosen = choose_people(spec, raw)
            if chosen is None:
                continue
            active, rescuer = chosen
            with Image.open(source_path) as opened:
                full = opened.convert("RGB")
            crop = crop_geometry(active, full.width, full.height)
            labels = []
            transformed_active = transform_box(active, crop, full.width, full.height, 0)
            if transformed_active is None:
                continue
            labels.append(transformed_active)
            if rescuer is not None:
                transformed_rescuer = transform_box(rescuer, crop, full.width, full.height, 2)
                if transformed_rescuer is not None:
                    labels.append(transformed_rescuer)
            cropped = full.crop(crop)
            image_hash = difference_hash(cropped)
            minimum = min((image_hash ^ value).bit_count() for value in reference_hashes)
            if minimum <= NEAR_THRESHOLD:
                continue
            candidates.append(
                Candidate(
                    spec=spec,
                    index=index,
                    source_path=source_path,
                    image=cropped,
                    crop=crop,
                    labels=labels,
                    dhash=image_hash,
                    minimum_base_distance=minimum,
                )
            )
    return candidates


def select_maximin(candidates: list[Candidate]) -> list[Candidate]:
    selected: list[Candidate] = []
    counts = {spec.stem: 0 for spec in SOURCES}
    remaining = list(candidates)

    # Seed every reviewed behavior before global farthest-point selection.
    for spec in SOURCES:
        options = [item for item in remaining if item.spec == spec]
        if not options:
            continue
        candidate = max(options, key=lambda item: item.minimum_base_distance)
        if all((candidate.dhash ^ item.dhash).bit_count() > NEAR_THRESHOLD for item in selected):
            selected.append(candidate)
            counts[spec.stem] += 1
        remaining.remove(candidate)

    while remaining:
        eligible = [
            item
            for item in remaining
            if counts[item.spec.stem] < item.spec.max_selected
        ]
        if not eligible:
            break
        scored = []
        for item in eligible:
            selected_distance = min(
                ((item.dhash ^ other.dhash).bit_count() for other in selected),
                default=64,
            )
            scored.append((min(item.minimum_base_distance, selected_distance), item))
        distance, candidate = max(
            scored,
            key=lambda pair: (pair[0], pair[1].minimum_base_distance, -pair[1].index),
        )
        remaining.remove(candidate)
        if distance <= NEAR_THRESHOLD:
            continue
        selected.append(candidate)
        counts[candidate.spec.stem] += 1
    return sorted(selected, key=lambda item: (item.spec.stem, item.index))


def write_label(path: Path, labels: list[Box]) -> None:
    lines = [
        f"{box.cls} {box.xc:.6f} {box.yc:.6f} {box.width:.6f} {box.height:.6f}"
        for box in labels
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if OUTPUT.exists() or DATA_YAML.exists():
        raise FileExistsError("v4 output already exists; remove it explicitly before rebuilding")
    if not BASE.is_dir() or not FRAMES.is_dir() or not PRELABELS.is_dir():
        raise FileNotFoundError("base dataset, reviewed frames, or prelabels are missing")

    references = base_hashes()
    candidates = build_candidates(references)
    selected = select_maximin(candidates)
    if not selected:
        raise RuntimeError("no candidate survived the review and near-duplicate filters")

    shutil.copytree(BASE, OUTPUT)
    image_output = OUTPUT / "images" / "train"
    label_output = OUTPUT / "labels" / "train"
    manifest_rows = []
    for item in selected:
        name = f"dvids_{item.spec.stem}_{item.index:04d}_crop.jpg"
        item.image.save(image_output / name, quality=95, subsampling=0)
        write_label(label_output / f"{Path(name).stem}.txt", item.labels)
        timestamp = item.spec.segment_start_s + (item.index - 0.5) / 2.0
        manifest_rows.append(
            {
                "dataset_image": f"images/train/{name}",
                "dataset_label": f"labels/train/{Path(name).stem}.txt",
                "split": "train",
                "dvids_id": item.spec.dvids_id,
                "source_stem": item.spec.stem,
                "source_title": item.spec.title,
                "source_page": item.spec.page_url,
                "media_url": item.spec.media_url,
                "source_frame": item.source_path.relative_to(ROOT).as_posix(),
                "estimated_source_timestamp_s": f"{timestamp:.3f}",
                "crop_left": item.crop[0],
                "crop_top": item.crop[1],
                "crop_right": item.crop[2],
                "crop_bottom": item.crop[3],
                "minimum_dhash_distance_to_v3": item.minimum_base_distance,
                "license_status": "Public domain; DVIDS page marking",
                "review_basis": (
                    "explicit active-victim instructional title and/or visually reviewed "
                    "distress/reach/grip/block behavior"
                ),
            }
        )

    fields = list(manifest_rows[0])
    with (OUTPUT / "dvids_active_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    split_counts = {
        split: len(list((OUTPUT / "images" / split).glob("*")))
        for split in ("train", "val", "test")
    }
    source_counts = {
        spec.stem: sum(row["source_stem"] == spec.stem for row in manifest_rows)
        for spec in SOURCES
    }
    info = {
        "base_dataset": BASE.name,
        "output_dataset": OUTPUT.name,
        "added_images": len(selected),
        "candidate_crops_before_dhash_selection": len(candidates),
        "split_counts": split_counts,
        "source_counts": source_counts,
        "near_duplicate_threshold": NEAR_THRESHOLD,
        "new_data_split_policy": "train only; v3 validation and test sets copied unchanged",
        "labels": {"0": "active_drowning", "1": "passive_drowning", "2": "swimming"},
    }
    (OUTPUT / "dataset_info_v4.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / "DATASET_CARD_V4.md").write_text(
        "# Drowning Dataset v4 — DVIDS Active-Distress Expansion\n\n"
        f"- Base: `{BASE.name}`\n"
        f"- Added reviewed target crops: **{len(selected)}**\n"
        f"- Final splits: train **{split_counts['train']}**, val **{split_counts['val']}**, "
        f"test **{split_counts['test']}**\n"
        "- All additions are placed in train; v3 val/test are byte-identical copies.\n"
        "- Source pages mark the works public domain. Exact pages and media URLs are "
        "recorded in `dvids_active_manifest.csv`.\n"
        f"- Full-image dHash selection requires Hamming distance > {NEAR_THRESHOLD} "
        "from every v3 image and every selected addition.\n"
        "- v3 detections were used only to propose boxes. Human review determined the "
        "victim/rescuer roles and corrected the victim to `active_drowning`.\n"
        "- Limitation: the added actions come from one S3T instructional production, "
        "so they improve pose coverage but do not by themselves establish broad "
        "cross-domain generalization.\n",
        encoding="utf-8",
    )
    DATA_YAML.write_text(
        f"path: {OUTPUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n",
        encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
