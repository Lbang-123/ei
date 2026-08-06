"""Summarize provisional negative-video exposure and its statistical limits."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--segments",
        type=Path,
        default=ROOT / "data" / "video_candidate_segment_review.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "video_candidates" / "exposure_adequacy.json",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument(
        "--target-rates",
        type=float,
        nargs="+",
        default=[1.0, 0.5, 0.1],
        help="Target false-alarm-rate upper bounds in events per hour.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 < args.confidence < 1:
        raise ValueError("--confidence must be between 0 and 1")
    if any(rate <= 0 for rate in args.target_rates):
        raise ValueError("--target-rates values must be positive")

    with args.segments.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    eligible = [
        row
        for row in rows
        if row.get("score_eligibility", "").strip().startswith("eligible")
    ]
    seconds = sum(float(row["offset_s"]) - float(row["onset_s"]) for row in eligible)
    hours = seconds / 3600.0
    zero_event_numerator = -math.log(1.0 - args.confidence)
    zero_event_upper = zero_event_numerator / hours if hours else None

    targets = []
    for rate in args.target_rates:
        required_hours = zero_event_numerator / rate
        targets.append(
            {
                "target_upper_rate_per_hour": rate,
                "required_zero_event_hours": required_hours,
                "current_fraction_of_required_exposure": (
                    hours / required_hours if required_hours else None
                ),
                "additional_zero_event_hours_needed": max(0.0, required_hours - hours),
            }
        )

    report = {
        "status": "descriptive_only",
        "segment_review_status": "single_reviewer_draft",
        "eligible_segment_count": len(eligible),
        "eligible_video_count": len({row["candidate_id"] for row in eligible}),
        "provisional_negative_seconds": seconds,
        "provisional_negative_hours": hours,
        "one_false_alarm_would_equal_rate_per_hour": 1.0 / hours if hours else None,
        "hypothetical_zero_false_alarm_scenario": {
            "confidence": args.confidence,
            "poisson_one_sided_upper_rate_per_hour": zero_event_upper,
            "observed_result": False,
            "note": "No model inference has been run on these candidate segments.",
        },
        "zero_event_exposure_targets": targets,
        "limitations": [
            "The segments require independent continuous-video review.",
            "No usable positive event has been acquired or annotated.",
            "Exposure adequacy does not establish domain representativeness.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
