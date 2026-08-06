#!/usr/bin/env python3
"""Download four further explicit-rights rescue-training galleries for review."""

from pathlib import Path

import download_dvids_rescue_galleries as base


ROOT = Path(__file__).resolve().parents[1]
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round4"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round4"
base.SEEDS = (
    "https://www.dvidshub.net/image/5554392/unconscious-diver",
    "https://www.dvidshub.net/image/8438058/onslow-beach-marine-detachment-emergency-response-training-2024",
    "https://www.dvidshub.net/image/8371108/firefighters-enhance-aquatic-life-saving-skills-basic-watercraft-rescue-operator-course",
    "https://www.dvidshub.net/image/9140287/mcwss-comes-combat-center",
    "https://www.dvidshub.net/image/8882815/fdcc-swim-pre-assessment-french-5th-overseas-interarms-regiment-base",
)


if __name__ == "__main__":
    raise SystemExit(base.main())
