#!/usr/bin/env python3
"""Download three further explicit-rights water-rescue galleries for review."""

from pathlib import Path

import download_dvids_rescue_galleries as base


ROOT = Path(__file__).resolve().parents[1]
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round5"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round5"
base.SEEDS = (
    "https://www.dvidshub.net/image/9496430/us-marines-participate-in-water-survival-advanced-course",
    "https://www.dvidshub.net/image/9494827/us-marines-participate-in-water-survival-advanced-course",
    "https://www.dvidshub.net/image/9137059/mciws-come-combat-center",
)


if __name__ == "__main__":
    raise SystemExit(base.main())
