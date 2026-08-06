#!/usr/bin/env python3
"""Audit Wang et al. drowning frames with image checks and detector consensus.

The source annotation remains the authority that a person is drowning. Existing
three-class detectors are used only to propose an active/passive mapping and to
surface disagreements for review. Nothing is silently relabelled or deleted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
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


CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "datasets" / "_sources" / "wang_kaikai_subset_220" / "source_manifest.csv",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="Two or more independently trained three-class detector checkpoints.",
    )
    parser.add_argument(
        "--model-names",
        nargs="+",
        help="Short names matching --weights; defaults to checkpoint parent names.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "wang_subset_consensus_audit.csv",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--conf-thres", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.30)
    return parser.parse_args()


def read_yolo_boxes(path: Path, width: int, height: int) -> torch.Tensor:
    boxes: list[list[float]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        class_id, x, y, w, h = map(float, line.split())
        if int(class_id) != 2:  # Wang et al. class 2 is the source drowning class.
            continue
        boxes.append(
            [
                (x - w / 2) * width,
                (y - h / 2) * height,
                (x + w / 2) * width,
                (y + h / 2) * height,
            ]
        )
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def image_metrics(image: np.ndarray) -> dict[str, float | int | str]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, :-1] > resized[:, 1:]
    dhash = 0
    for bit in bits.ravel():
        dhash = (dhash << 1) | int(bit)
    return {
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "brightness": round(float(gray.mean()), 4),
        "contrast": round(float(gray.std()), 4),
        "laplacian_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 4),
        "dhash": f"{dhash:016x}",
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_image(image: np.ndarray, image_size: int, stride: int) -> np.ndarray:
    resized = letterbox(image, image_size, stride=stride, auto=False)[0]
    return np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1))


def match_predictions(
    detections: torch.Tensor, ground_truth: torch.Tensor, match_iou: float
) -> dict[str, float | int | str]:
    output: dict[str, float | int | str] = {
        "candidate_class": "",
        "tier": "unresolved",
        "matched_boxes": 0,
        "active_score": 0.0,
        "passive_score": 0.0,
        "swimming_score": 0.0,
        "mean_confidence": 0.0,
        "mean_iou": 0.0,
    }
    if len(detections) == 0 or len(ground_truth) == 0:
        return output
    overlaps = box_iou(ground_truth, detections[:, :4].cpu())
    scores = Counter()
    confidences: list[float] = []
    ious: list[float] = []
    used_predictions: set[int] = set()
    for gt_index in range(len(ground_truth)):
        ranked = torch.argsort(overlaps[gt_index], descending=True)
        selected = None
        for pred_index_tensor in ranked:
            pred_index = int(pred_index_tensor)
            if pred_index not in used_predictions:
                selected = pred_index
                break
        if selected is None:
            continue
        best_iou = float(overlaps[gt_index, selected])
        if best_iou < match_iou:
            continue
        used_predictions.add(selected)
        prediction = detections[selected]
        class_id = int(prediction[5])
        confidence = float(prediction[4])
        scores[class_id] += confidence * best_iou
        confidences.append(confidence)
        ious.append(best_iou)
    if not confidences:
        return output
    winner, winner_score = max(scores.items(), key=lambda item: (item[1], -item[0]))
    ordered_scores = sorted(scores.values(), reverse=True)
    margin = winner_score - (ordered_scores[1] if len(ordered_scores) > 1 else 0.0)
    mean_confidence = float(np.mean(confidences))
    mean_iou = float(np.mean(ious))
    if mean_confidence >= 0.50 and mean_iou >= 0.50 and margin >= 0.10:
        tier = "high"
    elif mean_confidence >= 0.20 and mean_iou >= match_iou:
        tier = "medium"
    else:
        tier = "low"
    output.update(
        candidate_class=CLASS_NAMES[winner],
        tier=tier,
        matched_boxes=len(confidences),
        active_score=round(float(scores[0]), 6),
        passive_score=round(float(scores[1]), 6),
        swimming_score=round(float(scores[2]), 6),
        mean_confidence=round(mean_confidence, 6),
        mean_iou=round(mean_iou, 6),
    )
    return output


def run_model(
    rows: list[dict[str, str]],
    images: list[np.ndarray],
    ground_truth: list[torch.Tensor],
    weights: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict[str, float | int | str]]:
    model = DetectMultiBackend(weights, device=device, fp16=device.type != "cpu")
    stride = int(model.stride)
    image_size = int(check_img_size(args.imgsz, s=stride))
    model.warmup(imgsz=(1, 3, image_size, image_size))
    results: list[dict[str, float | int | str]] = []
    for batch_start in range(0, len(rows), args.batch_size):
        batch_images = images[batch_start : batch_start + args.batch_size]
        prepared = np.stack([prepare_image(image, image_size, stride) for image in batch_images])
        tensor = torch.from_numpy(prepared).to(device)
        tensor = tensor.half() if device.type != "cpu" else tensor.float()
        tensor /= 255.0
        predictions = non_max_suppression(
            model(tensor), args.conf_thres, args.nms_iou, max_det=100
        )
        for offset, (image, detections) in enumerate(zip(batch_images, predictions)):
            if len(detections):
                detections[:, :4] = scale_boxes(tensor.shape[2:], detections[:, :4], image.shape)
            gt = ground_truth[batch_start + offset]
            results.append(match_predictions(detections, gt, args.match_iou))
    return results


def main() -> None:
    args = parse_args()
    if args.model_names and len(args.model_names) != len(args.weights):
        raise ValueError("--model-names must have the same length as --weights")
    names = args.model_names or [path.resolve().parent.parent.name for path in args.weights]
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    with args.manifest.resolve().open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    images: list[np.ndarray] = []
    boxes: list[torch.Tensor] = []
    metrics: list[dict[str, float | int | str]] = []
    for row in rows:
        image_path = Path(row["local_image"])
        label_path = Path(row["local_label"])
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        images.append(image)
        boxes.append(read_yolo_boxes(label_path, image.shape[1], image.shape[0]))
        box_areas = [
            float((box[2] - box[0]) * (box[3] - box[1]) / (image.shape[0] * image.shape[1]))
            for box in boxes[-1]
        ]
        metrics.append(
            {
                **image_metrics(image),
                "sha256": sha256_file(image_path),
                "source_box_count": len(boxes[-1]),
                "min_box_area": round(min(box_areas, default=0.0), 8),
                "max_box_area": round(max(box_areas, default=0.0), 8),
            }
        )

    device = select_device(args.device)
    all_predictions = []
    for name, weights in zip(names, args.weights):
        print(f"Auditing with {name}: {weights}", flush=True)
        all_predictions.append(run_model(rows, images, boxes, weights.resolve(), device, args))

    output_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        flags: list[str] = []
        item_metrics = metrics[index]
        if float(item_metrics["laplacian_var"]) < 35:
            flags.append("likely_blur")
        if float(item_metrics["contrast"]) < 25:
            flags.append("low_contrast")
        if not 25 <= float(item_metrics["brightness"]) <= 230:
            flags.append("exposure_extreme")
        if int(item_metrics["source_box_count"]) == 0:
            flags.append("no_source_drowning_box")
        if float(item_metrics["min_box_area"]) < 0.0005:
            flags.append("extremely_tiny_box")

        classes = [str(predictions[index]["candidate_class"]) for predictions in all_predictions]
        tiers = [str(predictions[index]["tier"]) for predictions in all_predictions]
        resolved = [value for value, tier in zip(classes, tiers) if value and tier in {"high", "medium"}]
        votes = Counter(resolved)
        if votes:
            proposed_class, vote_count = max(votes.items(), key=lambda item: (item[1], item[0]))
        else:
            proposed_class, vote_count = "", 0
        conflict = len(votes) > 1
        if conflict:
            flags.append("model_class_conflict")
        if any(value == "swimming" for value in resolved):
            flags.append("model_source_conflict_swimming")
        if not resolved:
            flags.append("model_unresolved")

        severe_quality = any(
            flag in flags for flag in ("exposure_extreme", "no_source_drowning_box", "extremely_tiny_box")
        )
        if severe_quality:
            recommendation = "reject_quality"
        elif vote_count == len(args.weights) and proposed_class in {"active_drowning", "passive_drowning"}:
            recommendation = "consensus_keep"
        elif proposed_class in {"active_drowning", "passive_drowning"} and not conflict:
            recommendation = "source_keep_review_mapping"
        else:
            recommendation = "manual_review"

        output: dict[str, object] = {
            **row,
            **item_metrics,
            "proposed_class": proposed_class,
            "mapping_votes": vote_count,
            "quality_flags": ";".join(flags),
            "recommendation": recommendation,
        }
        for name, predictions in zip(names, all_predictions):
            output.update({f"{name}_{key}": value for key, value in predictions[index].items()})
        output_rows.append(output)

    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    with args.output.resolve().open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    summary = {
        "source": "Wang et al. drowning-detection-dataset",
        "paper_doi": rows[0].get("paper_doi", ""),
        "license_caveat": rows[0].get("license", ""),
        "images": len(output_rows),
        "models": dict(zip(names, [str(path.resolve()) for path in args.weights])),
        "recommendations": dict(Counter(str(row["recommendation"]) for row in output_rows)),
        "proposed_classes": dict(Counter(str(row["proposed_class"]) or "unresolved" for row in output_rows)),
        "quality_flags": dict(
            Counter(
                flag
                for row in output_rows
                for flag in str(row["quality_flags"]).split(";")
                if flag
            )
        ),
        "method_note": (
            "Source drowning labels are preserved. Detector consensus only proposes the "
            "active/passive mapping; disagreements remain review items."
        ),
    }
    summary_path = args.output.resolve().with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
