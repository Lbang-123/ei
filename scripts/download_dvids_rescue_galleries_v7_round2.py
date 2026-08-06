#!/usr/bin/env python3
"""Download a second, separately audited batch of DVIDS rescue galleries."""

from pathlib import Path

import download_dvids_rescue_galleries as base


ROOT = Path(__file__).resolve().parents[1]
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7_round2"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round2"
base.SEEDS = (
    "https://www.dvidshub.net/image/6125518/water-survival",
    "https://www.dvidshub.net/image/8041601/cnrj-fire-emergency-services-water-rescue-training",
)


if __name__ == "__main__":
    raise SystemExit(base.main())
