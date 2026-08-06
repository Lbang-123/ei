#!/usr/bin/env python3
"""Download a third DVIDS gallery centered on unconscious-victim rescue."""

from pathlib import Path

import download_dvids_rescue_galleries as base


ROOT = Path(__file__).resolve().parents[1]
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round3"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round3"
base.SEEDS = (
    "https://www.dvidshub.net/image/8220787/waterman-wisdom-instructors-teach-special-forces-essential-mrv-skill-sets-mcbh",
)


if __name__ == "__main__":
    raise SystemExit(base.main())
