#!/usr/bin/env python3
"""Non-destructively triage coarse SPT COCO labels with the current detector."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import check_img_size, non_max_suppression, scale_boxes
from utils.metrics import box_iou
from utils.torch_utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.30)
    return parser.parse_args()


def prepare_image(path: Path, image_size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    original = cv2.imread(str(path))
    if original is None:
        raise ValueError(f"Cannot read image: {path}")
    resized = letterbox(original, image_size, stride=stride, auto=False)[0]
    tensor_image = resized[:, :, ::-1].transpose(2, 0, 1)
    return original, np.ascontiguousarray(tensor_image)


def boxes_for_class(annotations: list[dict], category_id: int) -> torch.Tensor:
    boxes = []
    for annotation in annotations:
        if annotation["category_id"] != category_id:
            continue
        x, y, width, height = map(float, annotation["bbox"])
        boxes.append([x, y, x + width, y + height])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def drowning_vote(
    detections: torch.Tensor, ground_truth: torch.Tensor, match_iou: float
) -> dict[str, object]:
    result = {
        "candidate_class": "",
        "triage_tier": "unresolved",
        "matched_boxes": 0,
        "active_score": 0.0,
        "passive_score": 0.0,
        "mean_confidence": 0.0,
        "mean_iou": 0.0,
    }
    if len(detections) == 0 or len(ground_truth) == 0:
        return result
    candidates = detections[(detections[:, 5] == 0) | (detections[:, 5] == 1)]
    if len(candidates) == 0:
        return result
    overlaps = box_iou(ground_truth, candidates[:, :4].cpu())
    confidences, ious = [], []
    active_score = passive_score = 0.0
    for ground_truth_index in range(len(ground_truth)):
        best_iou, prediction_index = overlaps[ground_truth_index].max(dim=0)
        if float(best_iou) < match_iou:
            continue
        prediction = candidates[int(prediction_index)]
        confidence = float(prediction[4])
        score = confidence * float(best_iou)
        if int(prediction[5]) == 0:
            active_score += score
        else:
            passive_score += score
        confidences.append(confidence)
        ious.append(float(best_iou))
    if not confidences:
        return result
    candidate = "active_drowning" if active_score > passive_score else "passive_drowning"
    mean_confidence = float(np.mean(confidences))
    mean_iou = float(np.mean(ious))
    if mean_confidence >= 0.50 and mean_iou >= 0.50:
        tier = "high_confidence_candidate"
    elif mean_confidence >= 0.20 and mean_iou >= 0.30:
        tier = "medium_confidence_candidate"
    else:
        tier = "unresolved"
        candidate = ""
    result.update(
        candidate_class=candidate,
        triage_tier=tier,
        matched_boxes=len(confidences),
        active_score=round(active_score, 6),
        passive_score=round(passive_score, 6),
        mean_confidence=round(mean_confidence, 6),
        mean_iou=round(mean_iou, 6),
    )
    return result


def main() -> None:
    args = parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        review_rows = [row for row in csv.DictReader(handle) if row["decision"] == "review"]
    coco = json.loads(args.coco.read_text(encoding="utf-8"))
    category_ids = {category["name"]: category["id"] for category in coco["categories"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)

    device = select_device(args.device)
    model = DetectMultiBackend(args.weights, device=device, fp16=device.type != "cpu")
    stride = int(model.stride)
    image_size = int(check_img_size(args.imgsz, s=stride))
    model.warmup(imgsz=(1, 3, image_size, image_size))
    drowning_id = category_ids["Drowning"]

    output_rows = []
    for batch_start in range(0, len(review_rows), args.batch_size):
        batch_rows = review_rows[batch_start : batch_start + args.batch_size]
        originals, prepared = [], []
        for row in batch_rows:
            original, tensor_image = prepare_image(args.image_root / row["file_name"], image_size, stride)
            originals.append(original)
            prepared.append(tensor_image)
        tensor = torch.from_numpy(np.stack(prepared)).to(device)
        tensor = tensor.half() if device.type != "cpu" else tensor.float()
        tensor /= 255.0
        predictions = non_max_suppression(
            model(tensor), args.conf_thres, args.nms_iou, max_det=100
        )
        for row, original, detections in zip(batch_rows, originals, predictions):
            if len(detections):
                detections[:, :4] = scale_boxes(
                    tensor.shape[2:], detections[:, :4], original.shape
                ).round()
            image_id = int(row["image_id"])
            drowning_boxes = boxes_for_class(annotations_by_image[image_id], drowning_id)
            result = drowning_vote(detections, drowning_boxes, args.match_iou)
            output_rows.append(
                {
                    **row,
                    "drowning_box_count": len(drowning_boxes),
                    **result,
                    "manual_decision": "",
                    "reviewer_note": "",
                }
            )
        completed = min(batch_start + len(batch_rows), len(review_rows))
        if completed % 240 == 0 or completed == len(review_rows):
            print(f"Processed {completed}/{len(review_rows)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    counts: dict[str, int] = defaultdict(int)
    for row in output_rows:
        counts[row["triage_tier"]] += 1
    print(json.dumps(dict(counts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
