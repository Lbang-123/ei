"""Render val passive-drowning failures for data-coverage diagnosis."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from summarize_v7_fixed_comparison import iou, parse_label


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "drowning_10k_multisource_v7"
BASELINE = ROOT / "runs" / "drowning_v7_fixed_comparison_20260727" / "v6_val" / "labels"
CANDIDATE = ROOT / "runs" / "drowning_v7_val_blend_screen" / "alpha_0_75_val" / "labels"
REPORT = ROOT / "reports" / "drowning_v7_val_passive_failure_review"
COLORS = {0: (220, 55, 55), 1: (255, 145, 25), 2: (40, 170, 90)}
CONF = 0.10


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def find_image(stem: str) -> Path:
    for suffix in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        path = DATASET / "images" / "val" / f"{stem}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(stem)


def match_summary(target: np.ndarray, predictions: np.ndarray) -> dict[str, float | bool | int]:
    passive = predictions[predictions[:, 0].astype(int) == 1]
    overlaps = iou(target, passive[:, 1:5]) if len(passive) else np.empty(0)
    valid = np.where((overlaps >= 0.5) & (passive[:, 5] >= 0.25))[0]
    return {
        "matched": bool(len(valid)),
        "best_iou": float(overlaps.max()) if len(overlaps) else 0.0,
        "best_conf": float(passive[np.argmax(overlaps), 5]) if len(overlaps) else 0.0,
        "passive_predictions_at_0_10": int(np.sum(passive[:, 5] >= CONF)),
    }


def denormalize(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    return (
        int(round(box[0] * width)),
        int(round(box[1] * height)),
        int(round(box[2] * width)),
        int(round(box[3] * height)),
    )


def panel(
    image: Image.Image,
    target: np.ndarray,
    predictions: np.ndarray,
    heading: str,
) -> Image.Image:
    width, height, header = 420, 310, 48
    canvas = Image.new("RGB", (width, height), "white")
    source = image.convert("RGB").copy()
    source.thumbnail((width, height - header), Image.Resampling.LANCZOS)
    x0 = (width - source.width) // 2
    y0 = header + (height - header - source.height) // 2
    canvas.paste(source, (x0, y0))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), heading, fill="black", font=font(14))

    box = denormalize(target, source.width, source.height)
    box = tuple(value + (x0 if index % 2 == 0 else y0) for index, value in enumerate(box))
    draw.rectangle(box, outline=(40, 110, 255), width=3)
    for prediction in predictions:
        if prediction[5] < CONF:
            continue
        class_id = int(prediction[0])
        pred_box = denormalize(prediction[1:5], source.width, source.height)
        pred_box = tuple(
            value + (x0 if index % 2 == 0 else y0)
            for index, value in enumerate(pred_box)
        )
        color = COLORS[class_id]
        draw.rectangle(pred_box, outline=color, width=2)
        draw.text(
            (pred_box[0] + 2, max(y0, pred_box[1] - 16)),
            f"{class_id}:{prediction[5]:.2f}",
            fill=color,
            font=font(13),
        )
    return canvas


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Review already exists: {REPORT}")
    rows = []
    records = []
    for label_path in sorted((DATASET / "labels" / "val").glob("*.txt")):
        ground_truth = parse_label(label_path, prediction=False)
        passive_targets = ground_truth[ground_truth[:, 0].astype(int) == 1]
        if not len(passive_targets):
            continue
        baseline = parse_label(BASELINE / label_path.name, prediction=True)
        candidate = parse_label(CANDIDATE / label_path.name, prediction=True)
        for target_index, target_row in enumerate(passive_targets):
            target = target_row[1:5]
            baseline_summary = match_summary(target, baseline)
            candidate_summary = match_summary(target, candidate)
            row = {
                "stem": label_path.stem,
                "target_index": target_index,
                **{f"baseline_{key}": value for key, value in baseline_summary.items()},
                **{f"candidate_{key}": value for key, value in candidate_summary.items()},
            }
            rows.append(row)
            records.append((row, target, baseline, candidate))

    records.sort(
        key=lambda item: (
            bool(item[0]["candidate_matched"]),
            float(item[0]["candidate_best_iou"]),
            str(item[0]["stem"]),
        )
    )
    REPORT.mkdir(parents=True)
    sheet_dir = REPORT / "sheets"
    sheet_dir.mkdir()
    selected = [record for record in records if not bool(record[0]["candidate_matched"])]
    sheet_paths = []
    for offset in range(0, len(selected), 8):
        chunk = selected[offset : offset + 8]
        sheet = Image.new("RGB", (1260, 310 * len(chunk)), (235, 235, 235))
        for row_index, (row, target, baseline, candidate) in enumerate(chunk):
            image = Image.open(find_image(str(row["stem"])))
            headings = (
                f'GT | {row["stem"]}',
                f'v6 match={row["baseline_matched"]} iou={row["baseline_best_iou"]:.2f}',
                f'a0.75 match={row["candidate_matched"]} iou={row["candidate_best_iou"]:.2f}',
            )
            panels = (
                panel(image, target, np.empty((0, 6)), headings[0]),
                panel(image, target, baseline, headings[1]),
                panel(image, target, candidate, headings[2]),
            )
            for column, rendered in enumerate(panels):
                sheet.paste(rendered, (column * 420, row_index * 310))
        path = sheet_dir / f"passive_failures_{offset // 8 + 1:02d}.jpg"
        sheet.save(path, quality=92)
        sheet_paths.append(path.relative_to(ROOT).as_posix())

    csv_path = REPORT / "failure_manifest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "VAL_PASSIVE_FAILURE_REVIEW_READY",
        "passive_targets": len(records),
        "candidate_false_negatives_at_conf_0_25_iou_0_50": len(selected),
        "sheets": sheet_paths,
        "box_legend": "blue=ground truth; red=active; orange=passive; green=swimming; predictions shown at conf>=0.10",
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
