#!/usr/bin/env python3
"""Build a conservative candidate pool from DVIDS video round 3."""

from pathlib import Path

import build_independent_sources_v7_candidate_pool as base


ROOT = Path(__file__).resolve().parents[1]
base.VIDEO_DIR = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round3" / "videos"
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round3_candidate_pool_v2"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round3_candidate_pool_v2"
base.CLASS_NAMES = {
    1: "passive_like_staged_victim_candidate",
    2: "water_activity_hard_negative",
    3: "ambiguous_rescue_context_excluded",
}

I = base.Interval
S = base.Source
P = "frame-by-frame review confirms a clearly supported supine or limp-looking staged victim"
H = "reviewed active swimming, water-survival exercise, or non-passive rescue lookalike"
A = "rescue context present but the visible posture/support is not consistently clear enough for a passive label"

base.SOURCES = (
    S(
        "DOD_103167486",
        456378,
        "Marine Combat Instructor of Water Survival Training",
        "https://www.dvidshub.net/video/456378/marine-combat-instructor-water-survival-training",
        "2016-03-27",
        "MCRD Parris Island, South Carolina, United States",
        "MCIWS_ParrisIsland_2016",
        (
            I(113.5, 118.5, 4.0, 1, P),
            I(179.0, 180.5, 4.0, 3, A),
            I(186.0, 191.5, 4.0, 1, P),
            I(214.0, 216.5, 4.0, 1, P),
            I(225.5, 227.0, 4.0, 3, A),
            I(5.0, 31.0, 1.0, 2, H),
            I(62.0, 82.0, 1.0, 2, H),
            I(130.0, 172.0, 1.0, 2, H),
            I(242.0, 244.0, 1.0, 2, H),
            I(228.0, 229.0, 2.0, 3, A),
            I(238.0, 239.0, 2.0, 3, A),
        ),
    ),
    S(
        "DOD_102093126",
        375177,
        "Marines Train in Scout Swimmers Course",
        "https://www.dvidshub.net/video/375177/marines-train-scout-swimmers-course",
        "2014-11-18",
        "Okinawa, Japan",
        "ScoutSwimmer_Okinawa_2014",
        (
            I(6.0, 10.0, 1.0, 2, H),
            I(22.0, 36.0, 1.0, 2, H),
        ),
    ),
)


if __name__ == "__main__":
    raise SystemExit(base.main())
