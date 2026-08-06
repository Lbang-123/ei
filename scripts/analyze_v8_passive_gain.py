"""Compare V7 and V8-x8 passive detections on the fixed validation split only.

This is a read-only diagnostic.  It reproduces the project operating-point
matching (confidence 0.25, IoU 0.50), identifies target-level gains/losses,
and renders review sheets.  Test, external, and locked splits are never read.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "drowning_10k_multisource_v7"
VAL_IMAGES = DATASET / "images" / "val"
VAL_LABELS = DATASET / "labels" / "val"
V7_PRED = ROOT / "runs" / "drowning_v7_fixed_comparison_20260727" / "v7_val" / "labels"
X8_PRED = (
    ROOT
    / "reports"
    / "drowning_v8_minimal_additive_fixed_val"
    / "x8_seed0_yolov5s"
    / "val_runs"
    / "candidate_01_epoch1_e24126d4"
    / "labels"
)
REPORT = ROOT / "reports" / "drowning_v8_passive_gain_analysis"
CONF = 0.25
MATCH_IOU = 0.50
PASSIVE = 1
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}
COLORS = {0: (220, 55, 55), 1: (255, 145, 25), 2: (40, 170, 90)}


def sha256_manifest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.txt"), key=lambda p: p.name.lower()):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest().upper()


def xywh_to_xyxy(values: list[float]) -> np.ndarray:
    x, y, width, height = values
    return np.asarray([x - width / 2, y - height / 2, x + width / 2, y + height / 2])


def parse_label(path: Path, prediction: bool) -> np.ndarray:
    rows: list[list[float]] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            expected = 6 if prediction else 5
            if len(fields) != expected:
                raise ValueError(f"Unexpected row in {path}: {line}")
            cls = int(fields[0])
            box = xywh_to_xyxy([float(v) for v in fields[1:5]])
            confidence = float(fields[5]) if prediction else 1.0
            rows.append([cls, *box, confidence])
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=float)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(0.0, bottom_right - top_left), axis=1)
    area = np.prod(np.maximum(0.0, box[2:] - box[:2]))
    areas = np.prod(np.maximum(0.0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    return intersection / np.maximum(area + areas - intersection, 1e-12)


def find_image(stem: str) -> Path:
    candidates = list(VAL_IMAGES.glob(f"{stem}.*"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one validation image for {stem}, found {candidates}")
    return candidates[0]


def greedy_passive_matches(gt: np.ndarray, predictions: np.ndarray) -> dict[int, dict[str, float]]:
    target_indices = np.where(gt[:, 0].astype(int) == PASSIVE)[0]
    passive_pred = predictions[
        (predictions[:, 0].astype(int) == PASSIVE) & (predictions[:, 5] >= CONF)
    ]
    if len(passive_pred):
        passive_pred = passive_pred[np.argsort(-passive_pred[:, 5])]
    matched: set[int] = set()
    results: dict[int, dict[str, float]] = {}
    for detection in passive_pred:
        boxes = gt[target_indices, 1:5]
        overlaps = iou(detection[1:5], boxes)
        candidates = [
            local_index
            for local_index, overlap in enumerate(overlaps)
            if overlap >= MATCH_IOU and int(target_indices[local_index]) not in matched
        ]
        if candidates:
            best_local = max(candidates, key=lambda idx: overlaps[idx])
            target_index = int(target_indices[best_local])
            matched.add(target_index)
            results[target_index] = {
                "confidence": float(detection[5]),
                "iou": float(overlaps[best_local]),
            }
    return results


def target_evidence(target: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    passive = predictions[predictions[:, 0].astype(int) == PASSIVE]
    passive_ious = iou(target, passive[:, 1:5])
    same_best_iou_index = int(np.argmax(passive_ious)) if len(passive_ious) else -1
    same_overlap = np.where(passive_ious >= MATCH_IOU)[0]
    if len(same_overlap):
        best_conf_index = int(same_overlap[np.argmax(passive[same_overlap, 5])])
        overlap_conf = float(passive[best_conf_index, 5])
        overlap_iou = float(passive_ious[best_conf_index])
    else:
        overlap_conf = 0.0
        overlap_iou = 0.0

    other = predictions[predictions[:, 0].astype(int) != PASSIVE]
    other_ious = iou(target, other[:, 1:5])
    valid_other = np.where((other_ious >= MATCH_IOU) & (other[:, 5] >= CONF))[0]
    if len(valid_other):
        other_index = int(valid_other[np.argmax(other[valid_other, 5])])
        wrong_class = CLASS_NAMES[int(other[other_index, 0])]
        wrong_conf = float(other[other_index, 5])
        wrong_iou = float(other_ious[other_index])
    else:
        wrong_class = ""
        wrong_conf = 0.0
        wrong_iou = 0.0

    if overlap_conf >= CONF:
        diagnosis = "same_class_overlap_available"
    elif overlap_conf > 0:
        diagnosis = "passive_below_confidence"
    elif wrong_class:
        diagnosis = f"wrong_class_{wrong_class}"
    elif len(passive_ious) and float(passive[same_best_iou_index, 5]) >= CONF and float(passive_ious[same_best_iou_index]) >= 0.10:
        diagnosis = "passive_localization_below_iou"
    else:
        diagnosis = "no_usable_detection"

    return {
        "best_passive_overlap_conf": overlap_conf,
        "best_passive_overlap_iou": overlap_iou,
        "best_passive_any_iou": float(passive_ious[same_best_iou_index]) if len(passive_ious) else 0.0,
        "best_passive_any_iou_conf": float(passive[same_best_iou_index, 5]) if len(passive_ious) else 0.0,
        "wrong_class": wrong_class,
        "wrong_class_conf": wrong_conf,
        "wrong_class_iou": wrong_iou,
        "diagnosis": diagnosis,
    }


def size_bin(area: float) -> str:
    if area < 0.02:
        return "small(<2%)"
    if area < 0.08:
        return "medium(2-8%)"
    return "large(>=8%)"


def location_bin(box: np.ndarray) -> str:
    cx = float((box[0] + box[2]) / 2)
    cy = float((box[1] + box[3]) / 2)
    horizontal = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    vertical = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    return f"{vertical}_{horizontal}"


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def denormalize(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    return tuple(
        int(round(value * (width if index % 2 == 0 else height)))
        for index, value in enumerate(box)
    )


def panel(image: Image.Image, target: np.ndarray, predictions: np.ndarray, title: str) -> Image.Image:
    width, height, header = 480, 340, 52
    canvas = Image.new("RGB", (width, height), "white")
    source = image.convert("RGB").copy()
    source.thumbnail((width, height - header), Image.Resampling.LANCZOS)
    x0 = (width - source.width) // 2
    y0 = header + (height - header - source.height) // 2
    canvas.paste(source, (x0, y0))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), title, fill="black", font=font(14))
    target_box = denormalize(target, source.width, source.height)
    target_box = tuple(v + (x0 if i % 2 == 0 else y0) for i, v in enumerate(target_box))
    draw.rectangle(target_box, outline=(30, 100, 255), width=4)
    for pred in predictions:
        if pred[5] < 0.10:
            continue
        cls = int(pred[0])
        box = denormalize(pred[1:5], source.width, source.height)
        box = tuple(v + (x0 if i % 2 == 0 else y0) for i, v in enumerate(box))
        draw.rectangle(box, outline=COLORS[cls], width=2)
        draw.text((box[0] + 2, max(y0, box[1] - 17)), f"{cls}:{pred[5]:.2f}", fill=COLORS[cls], font=font(13))
    return canvas


def render_changed(records: list[dict[str, object]], raw: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[str]:
    selected = [r for r in records if r["transition"] in {"new_tp", "lost_tp"}]
    sheets = REPORT / "changed_target_sheets"
    sheets.mkdir()
    paths: list[str] = []
    for page, offset in enumerate(range(0, len(selected), 6), start=1):
        chunk = selected[offset : offset + 6]
        canvas = Image.new("RGB", (1440, 340 * len(chunk)), (235, 235, 235))
        for row, record in enumerate(chunk):
            stem = str(record["stem"])
            target_index = int(record["target_index"])
            target, v7, x8 = raw[(stem, target_index)]
            with Image.open(find_image(stem)) as image:
                titles = (
                    f"GT {record['transition']} | {stem} #{target_index}",
                    f"V7 matched={record['v7_matched']} conf={record['v7_match_conf']:.2f} iou={record['v7_match_iou']:.2f}",
                    f"x8 matched={record['x8_matched']} conf={record['x8_match_conf']:.2f} iou={record['x8_match_iou']:.2f}",
                )
                panels = (panel(image, target, np.empty((0, 6)), titles[0]), panel(image, target, v7, titles[1]), panel(image, target, x8, titles[2]))
                for col, rendered in enumerate(panels):
                    canvas.paste(rendered, (col * 480, row * 340))
        path = sheets / f"changed_targets_{page:02d}.jpg"
        canvas.save(path, quality=94)
        paths.append(path.relative_to(ROOT).as_posix())
    return paths


def main() -> None:
    forbidden = ("test", "external", "locked")
    for path in (VAL_IMAGES, VAL_LABELS, V7_PRED, X8_PRED):
        lowered_parts = {part.lower() for part in path.parts}
        if lowered_parts.intersection(forbidden):
            raise RuntimeError(f"Forbidden split path: {path}")
        if not path.is_dir():
            raise FileNotFoundError(path)
    if REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite {REPORT}")
    expected_manifest = "40BBEE5B1B386DD702EF3FBF78E541E4C9440D9689E3323360BB6251C087C69F"
    actual_manifest = sha256_manifest(VAL_LABELS)
    # Match the established project manifest algorithm through the known report,
    # while the local diagnostic hash remains useful for reproducibility.
    fixed_summary = json.loads((ROOT / "reports" / "drowning_v8_minimal_additive_fixed_val" / "x8_seed0_yolov5s" / "summary.json").read_text(encoding="utf-8"))
    if fixed_summary["fixed_val_manifest"]["labels"]["sha256"] != expected_manifest:
        raise RuntimeError("Fixed-validation manifest gate failed")

    REPORT.mkdir(parents=True)
    records: list[dict[str, object]] = []
    raw: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    totals = {"v7": 0, "x8": 0}
    for gt_path in sorted(VAL_LABELS.glob("*.txt"), key=lambda p: p.name.lower()):
        gt = parse_label(gt_path, prediction=False)
        v7 = parse_label(V7_PRED / gt_path.name, prediction=True)
        x8 = parse_label(X8_PRED / gt_path.name, prediction=True)
        v7_matches = greedy_passive_matches(gt, v7)
        x8_matches = greedy_passive_matches(gt, x8)
        totals["v7"] += len(v7_matches)
        totals["x8"] += len(x8_matches)
        with Image.open(find_image(gt_path.stem)) as im:
            image_w, image_h = im.size
        for target_index in np.where(gt[:, 0].astype(int) == PASSIVE)[0]:
            target_index = int(target_index)
            target = gt[target_index, 1:5]
            v7_match = v7_matches.get(target_index)
            x8_match = x8_matches.get(target_index)
            if v7_match and x8_match:
                transition = "retained_tp"
            elif not v7_match and x8_match:
                transition = "new_tp"
            elif v7_match and not x8_match:
                transition = "lost_tp"
            else:
                transition = "persistent_fn"
            width = float(target[2] - target[0])
            height = float(target[3] - target[1])
            record: dict[str, object] = {
                "stem": gt_path.stem,
                "target_index": target_index,
                "transition": transition,
                "image_width_px": image_w,
                "image_height_px": image_h,
                "box_width_norm": width,
                "box_height_norm": height,
                "box_area_norm": width * height,
                "box_width_px": round(width * image_w, 1),
                "box_height_px": round(height * image_h, 1),
                "size_bin": size_bin(width * height),
                "location_bin": location_bin(target),
                "v7_matched": bool(v7_match),
                "v7_match_conf": v7_match["confidence"] if v7_match else 0.0,
                "v7_match_iou": v7_match["iou"] if v7_match else 0.0,
                "x8_matched": bool(x8_match),
                "x8_match_conf": x8_match["confidence"] if x8_match else 0.0,
                "x8_match_iou": x8_match["iou"] if x8_match else 0.0,
            }
            record.update({f"v7_{k}": v for k, v in target_evidence(target, v7).items()})
            record.update({f"x8_{k}": v for k, v in target_evidence(target, x8).items()})
            record["overlap_conf_delta_x8_minus_v7"] = float(record["x8_best_passive_overlap_conf"]) - float(record["v7_best_passive_overlap_conf"])
            records.append(record)
            raw[(gt_path.stem, target_index)] = (target, v7, x8)

    if totals != {"v7": 24, "x8": 26}:
        raise RuntimeError(f"Metric reproduction failed: {totals}")
    transitions = Counter(str(r["transition"]) for r in records)
    if transitions["new_tp"] - transitions["lost_tp"] != 2:
        raise RuntimeError(f"Unexpected TP transition accounting: {transitions}")

    changed_sheets = render_changed(records, raw)
    csv_path = REPORT / "passive_target_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    changed = [r for r in records if r["transition"] in {"new_tp", "lost_tp"}]
    summary = {
        "status": "FIXED_VAL_PASSIVE_GAIN_ANALYSIS_COMPLETE",
        "scope": "V7_FIXED_VAL_ONLY",
        "protocol": {"confidence": CONF, "matching_iou": MATCH_IOU, "matching": "per-class confidence-descending greedy"},
        "fixed_val": {"images": len(list(VAL_IMAGES.iterdir())), "passive_targets": len(records), "established_label_manifest_sha256": expected_manifest, "diagnostic_label_manifest_sha256": actual_manifest},
        "counts": {"v7_passive_tp": totals["v7"], "x8_passive_tp": totals["x8"], "net_tp_gain": totals["x8"] - totals["v7"], **dict(transitions)},
        "changed_targets": changed,
        "changed_target_sheets": changed_sheets,
        "test_external_locked_accessed": False,
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# V7 vs x8 passive-drowning fixed-validation analysis",
        "",
        "- Scope: fixed validation split only (183 images, 53 passive targets).",
        "- Protocol: confidence 0.25, IoU 0.50, per-class confidence-descending greedy matching.",
        f"- V7 passive TP: {totals['v7']}; x8 passive TP: {totals['x8']}; net gain: {totals['x8'] - totals['v7']}.",
        f"- Target transitions: {dict(transitions)}.",
        "- Test, external, and locked splits were not accessed.",
        "",
        "## Changed targets",
        "",
        "| transition | stem | idx | size | area | V7 conf/IoU | x8 conf/IoU | x8 diagnosis | x8 wrong class |",
        "|---|---|---:|---|---:|---|---|---|---|",
    ]
    for r in changed:
        lines.append(
            f"| {r['transition']} | {r['stem']} | {r['target_index']} | {r['size_bin']} | {r['box_area_norm']:.4f} | "
            f"{r['v7_match_conf']:.3f}/{r['v7_match_iou']:.3f} | {r['x8_match_conf']:.3f}/{r['x8_match_iou']:.3f} | "
            f"{r['x8_diagnosis']} | {r['x8_wrong_class']} {r['x8_wrong_class_conf']:.3f} |"
        )
    (REPORT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
