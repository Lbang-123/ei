#!/usr/bin/env python3
"""Use checkpoint consensus to prioritize ambiguous active/passive labels.

This script is intentionally non-destructive. It writes candidate decisions to
CSV and never changes the staged images or YOLO annotations.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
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


DEFAULT_WEIGHTS = [
    ROOT / "runs" / "paper_experiments_v2" / f"yolov5s_default_seed{seed}" / "weights" / "best.pt"
    for seed in range(5)
]


def source_group(original_image: str) -> str:
    stem = re.sub(r"\.rf\.[0-9a-f]{16,}$", "", Path(original_image).stem, flags=re.IGNORECASE)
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
    return group or Path(original_image).stem.lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "datasets" / "staging" / "mibugi_v6_2000" / "staging_manifest.csv",
    )
    parser.add_argument("--weights", type=Path, nargs="+", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "mibugi_drowning_triage.csv")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.30)
    parser.add_argument("--source-drowning-class", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0, help="0 processes the full review queue")
    return parser.parse_args()


def read_source_boxes(label_path: Path, width: int, height: int, drowning_class: int) -> torch.Tensor:
    boxes = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) != 5 or int(parts[0]) != drowning_class:
            continue
        x, y, box_width, box_height = map(float, parts[1:])
        boxes.append([
            (x - box_width / 2) * width,
            (y - box_height / 2) * height,
            (x + box_width / 2) * width,
            (y + box_height / 2) * height,
        ])
    return torch.tensor(boxes, dtype=torch.float32)


def prepare_image(path: Path, imgsz: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    resized = letterbox(image, imgsz, stride=stride, auto=False)[0]
    tensor_image = resized[:, :, ::-1].transpose(2, 0, 1)
    return image, np.ascontiguousarray(tensor_image)


def model_vote(
    detections: torch.Tensor,
    ground_truth: torch.Tensor,
    match_iou: float,
) -> tuple[str, float, float]:
    if len(detections) == 0 or len(ground_truth) == 0:
        return "no_match", 0.0, 0.0
    candidate = detections[(detections[:, 5] == 0) | (detections[:, 5] == 1)]
    if len(candidate) == 0:
        return "no_match", 0.0, 0.0
    overlaps = box_iou(ground_truth, candidate[:, :4].cpu())
    active_score = 0.0
    passive_score = 0.0
    matched_confidences = []
    matched_ious = []
    for gt_index in range(len(ground_truth)):
        best_iou, pred_index = overlaps[gt_index].max(dim=0)
        if float(best_iou) < match_iou:
            continue
        prediction = candidate[int(pred_index)]
        confidence = float(prediction[4])
        score = confidence * float(best_iou)
        if int(prediction[5]) == 0:
            active_score += score
        else:
            passive_score += score
        matched_confidences.append(confidence)
        matched_ious.append(float(best_iou))
    if not matched_confidences:
        return "no_match", 0.0, 0.0
    vote = "active_drowning" if active_score > passive_score else "passive_drowning"
    return vote, float(np.mean(matched_confidences)), float(np.mean(matched_ious))


def consensus(votes: list[tuple[str, float, float]], model_count: int) -> dict[str, object]:
    valid = [vote for vote in votes if vote[0] != "no_match"]
    active = sum(vote[0] == "active_drowning" for vote in valid)
    passive = sum(vote[0] == "passive_drowning" for vote in valid)
    winner = "active_drowning" if active > passive else "passive_drowning"
    winner_votes = active if winner == "active_drowning" else passive
    winner_rows = [vote for vote in valid if vote[0] == winner]
    mean_conf = float(np.mean([vote[1] for vote in winner_rows])) if winner_rows else 0.0
    mean_iou = float(np.mean([vote[2] for vote in winner_rows])) if winner_rows else 0.0
    if model_count >= 4 and winner_votes >= model_count - 1 and mean_conf >= 0.35 and mean_iou >= 0.40:
        tier = "high_confidence_candidate"
    elif winner_votes >= max(2, (model_count + 1) // 2) and mean_conf >= 0.20 and mean_iou >= 0.30:
        tier = "medium_confidence_candidate"
    else:
        tier = "unresolved"
    return {
        "candidate_class": winner if tier != "unresolved" else "",
        "triage_tier": tier,
        "active_votes": active,
        "passive_votes": passive,
        "no_match_votes": model_count - len(valid),
        "winner_mean_confidence": round(mean_conf, 6),
        "winner_mean_iou": round(mean_iou, 6),
    }


def main() -> None:
    args = parse_args()
    weights = [path.resolve() for path in args.weights]
    missing = [str(path) for path in weights if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    with args.manifest.resolve().open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["status"] == "review" and row["reason"] == "ambiguous_source_class"
        ]
    if args.max_images:
        rows = rows[: args.max_images]

    device = select_device(args.device)
    models = [DetectMultiBackend(path, device=device, fp16=device.type != "cpu") for path in weights]
    stride = max(int(model.stride) for model in models)
    imgsz = int(check_img_size(args.imgsz, s=stride))
    for model in models:
        model.warmup(imgsz=(1, 3, imgsz, imgsz))

    output_rows = []
    for batch_start in range(0, len(rows), args.batch_size):
        batch_rows = rows[batch_start: batch_start + args.batch_size]
        originals, prepared, gt_boxes = [], [], []
        for row in batch_rows:
            original, tensor_image = prepare_image(Path(row["staged_image"]), imgsz, stride)
            originals.append(original)
            prepared.append(tensor_image)
            gt_boxes.append(read_source_boxes(
                Path(row["staged_label"]), original.shape[1], original.shape[0], args.source_drowning_class
            ))
        tensor = torch.from_numpy(np.stack(prepared)).to(device)
        tensor = tensor.half() if device.type != "cpu" else tensor.float()
        tensor /= 255.0
        all_votes: list[list[tuple[str, float, float]]] = [[] for _ in batch_rows]
        for model in models:
            predictions = non_max_suppression(
                model(tensor), args.conf_thres, args.nms_iou, max_det=100
            )
            for index, detections in enumerate(predictions):
                if len(detections):
                    detections[:, :4] = scale_boxes(
                        tensor.shape[2:], detections[:, :4], originals[index].shape
                    ).round()
                all_votes[index].append(model_vote(detections, gt_boxes[index], args.match_iou))
        for row, votes, ground_truth in zip(batch_rows, all_votes, gt_boxes):
            result = {
                "original_image": row["original_image"],
                "source_group": source_group(row["original_image"]),
                "staged_image": row["staged_image"],
                "source_classes": row["source_classes"],
                "drowning_box_count": len(ground_truth),
                **consensus(votes, len(models)),
                "model_votes": json.dumps(votes, ensure_ascii=False),
                "manual_decision": "",
                "reviewer_note": "",
            }
            output_rows.append(result)
        print(f"Processed {min(batch_start + len(batch_rows), len(rows))}/{len(rows)}", flush=True)

    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    with args.output.resolve().open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]) if output_rows else [])
        if output_rows:
            writer.writeheader()
            writer.writerows(output_rows)
    summary = {}
    for row in output_rows:
        summary[row["triage_tier"]] = summary.get(row["triage_tier"], 0) + 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
