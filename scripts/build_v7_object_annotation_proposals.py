#!/usr/bin/env python3
"""Fuse two drowning detectors into reviewable v7 object-label proposals.

Image-level routing was established by source/sequence review.  Detector output
is used only to localize the routed subject.  Every proposal remains pending
until the generated overlays receive the second visual QA pass.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
STAGING_REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_object_annotation_staging_v1"
STAGING_MANIFEST = STAGING_REPORT / "staging_manifest.csv"
BATNET = STAGING_REPORT / "proposals_batnet" / "labels"
YOLOV5S = STAGING_REPORT / "proposals_yolov5s" / "labels"
COCO = STAGING_REPORT / "proposals_coco_person" / "labels"
OUTPUT = ROOT / "datasets" / "_staging" / "v7_object_annotation_proposals_v1"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_object_annotation_proposals_v1"


@dataclass(frozen=True)
class Box:
    cls: int
    x: float
    y: float
    w: float
    h: float
    conf: float

    @property
    def area(self) -> float:
        return self.w * self.h

    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x - self.w / 2, self.y - self.h / 2, self.x + self.w / 2, self.y + self.h / 2


def read_boxes(path: Path) -> list[Box]:
    if not path.is_file():
        return []
    boxes: list[Box] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 6:
            raise ValueError(f"unexpected detector label: {path}: {line}")
        box = Box(int(values[0]), *(float(value) for value in values[1:]))
        if (
            0.0 <= box.x <= 1.0
            and 0.0 <= box.y <= 1.0
            and 0.0 < box.w <= 1.0
            and 0.0 < box.h <= 1.0
            and box.area >= 0.0004
        ):
            boxes.append(box)
    return boxes


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy()
    bx1, by1, bx2, by2 = b.xyxy()
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a.area + b.area - intersection
    return intersection / union if union > 0 else 0.0


def fuse(a: Box, b: Box, class_id: int) -> Box:
    wa = max(a.conf, 0.03)
    wb = max(b.conf, 0.03)
    total = wa + wb
    return Box(
        class_id,
        (a.x * wa + b.x * wb) / total,
        (a.y * wa + b.y * wb) / total,
        (a.w * wa + b.w * wb) / total,
        (a.h * wa + b.h * wb) / total,
        math.sqrt(a.conf * b.conf),
    )


def best_pair(
    first: list[Box],
    second: list[Box],
    minimum_iou: float,
) -> tuple[Box, Box, float] | None:
    matches = [(a, b, iou(a, b)) for a in first for b in second if iou(a, b) >= minimum_iou]
    if not matches:
        return None
    return max(matches, key=lambda item: (item[2], math.sqrt(item[0].conf * item[1].conf), item[0].area + item[1].area))


def coco_support(box: Box, coco: list[Box]) -> float:
    return max((iou(box, candidate) for candidate in coco), default=0.0)


def passive_proposal(a: list[Box], b: list[Box], coco: list[Box]) -> tuple[list[Box], str, str]:
    a1 = [box for box in a if box.cls == 1]
    b1 = [box for box in b if box.cls == 1]
    match = best_pair(a1, b1, 0.30)
    if match:
        proposal = fuse(match[0], match[1], 1)
        return [proposal], "A_two_model_class_consensus", f"class1_iou={match[2]:.4f}"

    mixed_matches: list[tuple[Box, Box, float]] = []
    for left, right in ((a1, b), (a, b1)):
        found = best_pair(left, right, 0.35)
        if found:
            mixed_matches.append(found)
    if mixed_matches:
        match = max(mixed_matches, key=lambda item: (item[2], item[0].conf + item[1].conf))
        proposal = fuse(match[0], match[1], 1)
        return [proposal], "B_one_model_class_plus_box_consensus", f"cross_class_iou={match[2]:.4f}"

    singles = a1 + b1
    if singles:
        proposal = max(singles, key=lambda box: (box.conf, coco_support(box, coco), box.area))
        support = coco_support(proposal, coco)
        return [Box(1, proposal.x, proposal.y, proposal.w, proposal.h, proposal.conf)], (
            "C_single_model_class_proposal"
        ), f"single_conf={proposal.conf:.4f};coco_iou={support:.4f}"

    match = best_pair(a, b, 0.40)
    if match:
        proposal = fuse(match[0], match[1], 1)
        return [proposal], "D_route_override_two_model_box_consensus", (
            f"source_classes={match[0].cls},{match[1].cls};iou={match[2]:.4f}"
        )
    return [], "E_no_reliable_object_proposal", "no compatible custom-detector box"


def swimming_proposals(a: list[Box], b: list[Box], coco: list[Box]) -> tuple[list[Box], str, str]:
    a2 = [box for box in a if box.cls == 2]
    b2 = [box for box in b if box.cls == 2]
    possible = sorted(
        ((iou(left, right), left, right) for left in a2 for right in b2 if iou(left, right) >= 0.30),
        reverse=True,
        key=lambda item: (item[0], item[1].conf + item[2].conf),
    )
    selected: list[Box] = []
    used_a: set[Box] = set()
    used_b: set[Box] = set()
    for overlap, left, right in possible:
        if left in used_a or right in used_b:
            continue
        proposal = fuse(left, right, 2)
        if not any(iou(proposal, existing) >= 0.60 for existing in selected):
            selected.append(proposal)
        used_a.add(left)
        used_b.add(right)

    if selected:
        # Crowded frames are kept in review but not silently promoted.  A
        # second-pass reviewer can reject them for likely incomplete coverage.
        return selected, "A_two_model_class_consensus", (
            f"matched_boxes={len(selected)};coco_people={len(coco)}"
        )

    singles = sorted(
        (
            box
            for box in a2 + b2
            if box.conf >= 0.12 and (not coco or coco_support(box, coco) >= 0.15)
        ),
        key=lambda box: (box.conf, coco_support(box, coco), box.area),
        reverse=True,
    )
    if singles:
        best = singles[0]
        return [Box(2, best.x, best.y, best.w, best.h, best.conf)], (
            "C_single_model_class_proposal"
        ), f"single_conf={best.conf:.4f};coco_iou={coco_support(best, coco):.4f};coco_people={len(coco)}"
    return [], "E_no_reliable_object_proposal", f"no class2 localization;coco_people={len(coco)}"


def link_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def draw_overlay(image: cv2.typing.MatLike, boxes: list[Box], heading: str, tier: str) -> cv2.typing.MatLike:
    output = image.copy()
    height, width = output.shape[:2]
    color = {
        "A": (30, 190, 30),
        "B": (0, 210, 230),
        "C": (0, 140, 255),
        "D": (30, 30, 230),
        "E": (90, 90, 90),
    }[tier[0]]
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy()
        p1 = (max(0, int(round(x1 * width))), max(0, int(round(y1 * height))))
        p2 = (min(width - 1, int(round(x2 * width))), min(height - 1, int(round(y2 * height))))
        cv2.rectangle(output, p1, p2, color, max(2, width // 500))
        cv2.putText(
            output,
            f"c{box.cls} {box.conf:.2f}",
            (p1[0], max(18, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(output, (0, 0), (width, 50), (0, 0, 0), -1)
    cv2.putText(output, heading[:105], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(output, tier[:105], (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return output


def write_sheets(items: list[tuple[dict[str, str], Path]], target: Path, columns: int = 4, rows: int = 4) -> int:
    target.mkdir(parents=True)
    page_size = columns * rows
    count = 0
    for start in range(0, len(items), page_size):
        page = items[start : start + page_size]
        thumbs: list[cv2.typing.MatLike] = []
        for _, path in page:
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(path)
            scale = min(420 / image.shape[1], 260 / image.shape[0])
            resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))
            canvas = 255 * (resized[0:1, 0:1] * 0 + 1)
            canvas = cv2.resize(canvas, (420, 260))
            canvas[:] = 18
            y = (260 - resized.shape[0]) // 2
            x = (420 - resized.shape[1]) // 2
            canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
            thumbs.append(canvas)
        while len(thumbs) < page_size:
            thumbs.append(18 * (thumbs[0] * 0 + 1))
        grid_rows = [cv2.hconcat(thumbs[offset : offset + columns]) for offset in range(0, page_size, columns)]
        sheet = cv2.vconcat(grid_rows)
        count += 1
        if not cv2.imwrite(str(target / f"sheet_{count:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 91]):
            raise OSError(target)
    return count


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("proposal output already exists; refusing to overwrite")
    image_dir = OUTPUT / "images"
    label_dir = OUTPUT / "labels"
    overlay_dir = REPORT / "overlays"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    overlay_dir.mkdir(parents=True)

    with STAGING_MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    output_rows: list[dict[str, str]] = []
    overlay_items: dict[str, list[tuple[dict[str, str], Path]]] = {"passive_drowning": [], "swimming": []}
    for row in rows:
        source_image = ROOT / row["staged_image"]
        stem = source_image.stem
        a = read_boxes(BATNET / f"{stem}.txt")
        b = read_boxes(YOLOV5S / f"{stem}.txt")
        coco = read_boxes(COCO / f"{stem}.txt")
        if row["routing_class_id"] == "1":
            proposals, tier, note = passive_proposal(a, b, coco)
        else:
            proposals, tier, note = swimming_proposals(a, b, coco)

        output_image = image_dir / source_image.name
        output_label = label_dir / f"{stem}.txt"
        method = link_or_copy(source_image, output_image)
        output_label.write_text(
            "".join(f"{box.cls} {box.x:.8f} {box.y:.8f} {box.w:.8f} {box.h:.8f}\n" for box in proposals),
            encoding="utf-8",
        )
        image = cv2.imread(str(source_image))
        if image is None:
            raise OSError(source_image)
        overlay = draw_overlay(
            image,
            proposals,
            f"{stem} | route={row['routing_class_name']} | source={row['source_id']}",
            tier,
        )
        overlay_path = overlay_dir / f"{stem}.jpg"
        if not cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(overlay_path)

        output_row = dict(row)
        output_row.update(
            {
                "proposal_image": output_image.relative_to(ROOT).as_posix(),
                "proposal_label": output_label.relative_to(ROOT).as_posix(),
                "proposal_overlay": overlay_path.relative_to(ROOT).as_posix(),
                "proposal_box_count": str(len(proposals)),
                "proposal_tier": tier,
                "proposal_note": note,
                "proposal_image_method": method,
                "second_pass_qa": "pending",
                "trainable_after_qa": "false",
            }
        )
        output_rows.append(output_row)
        overlay_items[row["routing_class_name"]].append((output_row, overlay_path))

    fields = list(output_rows[0])
    with (REPORT / "proposal_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    sheet_counts = {
        name: write_sheets(items, REPORT / f"{name}_review_sheets")
        for name, items in overlay_items.items()
    }
    tier_counts: dict[str, int] = {}
    for row in output_rows:
        tier_counts[row["proposal_tier"]] = tier_counts.get(row["proposal_tier"], 0) + 1
    summary = {
        "status": "object_proposals_pending_second_pass_overlay_qa",
        "images": len(output_rows),
        "routing_counts": {
            name: sum(row["routing_class_name"] == name for row in output_rows)
            for name in ("passive_drowning", "swimming")
        },
        "images_with_object_proposals": {
            name: sum(row["routing_class_name"] == name and int(row["proposal_box_count"]) > 0 for row in output_rows)
            for name in ("passive_drowning", "swimming")
        },
        "proposal_tier_counts": tier_counts,
        "review_sheet_counts": sheet_counts,
        "ground_truth_status": "not final until second-pass overlay decisions are recorded",
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
