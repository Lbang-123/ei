#!/usr/bin/env python3
"""Rank confirmatory errors and build auditable baseline/proposed review sheets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import summarize_locked_confirmatory_results as locked


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "locked_confirmatory_failure_review"
CSV_PATH = REPORT / "failure_ranking.csv"
SUMMARY_PATH = REPORT / "summary.json"
SHEET_DIR = REPORT / "sheets"
CONF = 0.25
IOU = 0.50
COLORS = {
    0: (220, 55, 55),
    1: (255, 166, 38),
    2: (40, 170, 90),
}


def font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def summarize_detection(
    record: dict[str, object], detections: np.ndarray
) -> dict[str, object]:
    target_class = int(record["class_id"])
    target_box = np.asarray(record["box"], dtype=float)
    if not len(detections):
        return {
            "matched": False,
            "match_conf": 0.0,
            "match_iou": 0.0,
            "top_conf": 0.0,
            "top_class": -1,
            "top_iou": 0.0,
            "false_positives": 0,
        }
    overlaps = locked.iou(target_box, detections[:, :4])
    same = detections[:, 5].astype(int) == target_class
    valid = np.where(same & (overlaps >= IOU) & (detections[:, 4] >= CONF))[0]
    best = valid[np.argmax(detections[valid, 4])] if len(valid) else None
    top = int(np.argmax(detections[:, 4]))
    false_positives = int(
        np.sum((detections[:, 4] >= CONF)) - (1 if best is not None else 0)
    )
    return {
        "matched": best is not None,
        "match_conf": float(detections[best, 4]) if best is not None else 0.0,
        "match_iou": float(overlaps[best]) if best is not None else 0.0,
        "top_conf": float(detections[top, 4]),
        "top_class": int(detections[top, 5]),
        "top_iou": float(overlaps[top]),
        "false_positives": false_positives,
    }


def denormalize(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    return (
        int(round(float(box[0]) * width)),
        int(round(float(box[1]) * height)),
        int(round(float(box[2]) * width)),
        int(round(float(box[3]) * height)),
    )


def draw_panel(
    image: Image.Image,
    record: dict[str, object],
    detections: np.ndarray,
    heading: str,
    panel_size: tuple[int, int] = (360, 280),
) -> Image.Image:
    panel_w, panel_h = panel_size
    header_h = 48
    canvas = Image.new("RGB", panel_size, "white")
    source = image.copy().convert("RGB")
    source.thumbnail((panel_w, panel_h - header_h), Image.Resampling.LANCZOS)
    x0 = (panel_w - source.width) // 2
    y0 = header_h + (panel_h - header_h - source.height) // 2
    canvas.paste(source, (x0, y0))
    draw = ImageDraw.Draw(canvas)
    small = font(14)
    draw.text((6, 4), heading, fill="black", font=small)
    target_class = int(record["class_id"])
    target_box = denormalize(np.asarray(record["box"]), source.width, source.height)
    target_box = tuple(value + (x0 if index % 2 == 0 else y0) for index, value in enumerate(target_box))
    draw.rectangle(target_box, outline=(40, 120, 255), width=3)
    for detection in detections:
        if float(detection[4]) < CONF:
            continue
        class_id = int(detection[5])
        box = denormalize(detection[:4], source.width, source.height)
        box = tuple(value + (x0 if index % 2 == 0 else y0) for index, value in enumerate(box))
        draw.rectangle(box, outline=COLORS.get(class_id, (0, 0, 0)), width=2)
        label = f'{locked.CLASS_NAMES.get(class_id, class_id)} {float(detection[4]):.2f}'
        draw.rectangle((box[0], max(y0, box[1] - 18), min(panel_w, box[0] + 170), box[1]), fill="white")
        draw.text((box[0] + 2, max(y0, box[1] - 17)), label, fill=COLORS.get(class_id, (0, 0, 0)), font=small)
    return canvas


def build_sheets(
    records_by_stem: dict[str, dict[str, object]],
    rankings: list[dict[str, object]],
    predictions: dict[str, dict[str, np.ndarray]],
) -> list[str]:
    SHEET_DIR.mkdir(parents=True)
    selected = rankings[:48]
    outputs = []
    for sheet_index in range(0, len(selected), 8):
        rows = selected[sheet_index : sheet_index + 8]
        sheet = Image.new("RGB", (1080, len(rows) * 280), (238, 238, 238))
        for row_index, row in enumerate(rows):
            stem = str(row["stem"])
            record = records_by_stem[stem]
            image_path = locked.DATASET / "images" / "test" / f"{stem}.jpg"
            image = Image.open(image_path)
            gt_panel = draw_panel(
                image,
                record,
                np.empty((0, 6)),
                f'GT {row["class_name"]} | {stem}',
            )
            baseline_panel = draw_panel(
                image,
                record,
                predictions["baseline_seed0"][stem],
                f'Baseline s0 | match={row["baseline_seed0_match"]}',
            )
            proposed_panel = draw_panel(
                image,
                record,
                predictions["proposed_seed0"][stem],
                f'Proposed s0 | match={row["proposed_seed0_match"]}',
            )
            y = row_index * 280
            sheet.paste(gt_panel, (0, y))
            sheet.paste(baseline_panel, (360, y))
            sheet.paste(proposed_panel, (720, y))
        path = SHEET_DIR / f"failure_review_{sheet_index // 8 + 1:02d}.jpg"
        sheet.save(path, quality=92)
        outputs.append(path.relative_to(ROOT).as_posix())
    return outputs


def main() -> int:
    if CSV_PATH.exists() or SUMMARY_PATH.exists() or SHEET_DIR.exists():
        raise FileExistsError("failure review outputs already exist; do not overwrite")
    if not locked.OUTPUT_JSON.is_file():
        raise RuntimeError("locked statistical summary is not complete")
    records = locked.load_ground_truth()
    records_by_stem = {str(row["stem"]): row for row in records}
    run_names = [
        *(f"baseline_seed{seed}" for seed in range(3)),
        *(f"proposed_seed{seed}" for seed in range(3)),
    ]
    predictions = {
        run_name: locked.load_predictions(run_name, records) for run_name in run_names
    }
    rankings: list[dict[str, object]] = []
    for record in records:
        stem = str(record["stem"])
        baseline = [
            summarize_detection(record, predictions[f"baseline_seed{seed}"][stem])
            for seed in range(3)
        ]
        proposed = [
            summarize_detection(record, predictions[f"proposed_seed{seed}"][stem])
            for seed in range(3)
        ]
        baseline_matches = sum(bool(row["matched"]) for row in baseline)
        proposed_matches = sum(bool(row["matched"]) for row in proposed)
        baseline_conf = float(np.mean([row["match_conf"] for row in baseline]))
        proposed_conf = float(np.mean([row["match_conf"] for row in proposed]))
        error_score = (
            10 * (3 - proposed_matches)
            + 4 * max(0, baseline_matches - proposed_matches)
            + 2 * sum(int(row["false_positives"]) for row in proposed)
            + max(0.0, baseline_conf - proposed_conf)
        )
        rankings.append(
            {
                "stem": stem,
                "source": record["source"],
                "timestamp_s": record["timestamp"],
                "class_id": record["class_id"],
                "class_name": locked.CLASS_NAMES[int(record["class_id"])],
                "baseline_seed_matches": baseline_matches,
                "proposed_seed_matches": proposed_matches,
                "match_change": proposed_matches - baseline_matches,
                "baseline_mean_match_conf": baseline_conf,
                "proposed_mean_match_conf": proposed_conf,
                "baseline_false_positives": sum(
                    int(row["false_positives"]) for row in baseline
                ),
                "proposed_false_positives": sum(
                    int(row["false_positives"]) for row in proposed
                ),
                "baseline_seed0_match": baseline[0]["matched"],
                "proposed_seed0_match": proposed[0]["matched"],
                "error_score": error_score,
                "visual_category": "PENDING_OVERLAY_REVIEW",
                "review_note": "",
            }
        )
    rankings.sort(
        key=lambda row: (
            -float(row["error_score"]),
            int(row["proposed_seed_matches"]),
            str(row["stem"]),
        )
    )
    REPORT.mkdir(parents=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rankings[0]))
        writer.writeheader()
        writer.writerows(rankings)
    sheets = build_sheets(records_by_stem, rankings, predictions)
    class_summary = {}
    for class_id, class_name in locked.CLASS_NAMES.items():
        rows = [row for row in rankings if int(row["class_id"]) == class_id]
        class_summary[class_name] = {
            "images": len(rows),
            "baseline_matches_across_three_seeds": sum(
                int(row["baseline_seed_matches"]) for row in rows
            ),
            "proposed_matches_across_three_seeds": sum(
                int(row["proposed_seed_matches"]) for row in rows
            ),
            "improved_images": sum(int(row["match_change"]) > 0 for row in rows),
            "regressed_images": sum(int(row["match_change"]) < 0 for row in rows),
        }
    payload = {
        "status": "RANKED_FOR_VISUAL_REVIEW",
        "operating_point": {"confidence": CONF, "iou": IOU},
        "class_summary": class_summary,
        "review_sheets": sheets,
        "warning": (
            "visual categories remain pending until the overlay sheets are reviewed; "
            "rank scores are not independent statistical observations"
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

