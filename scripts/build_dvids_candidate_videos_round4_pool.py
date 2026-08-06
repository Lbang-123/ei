#!/usr/bin/env python3
"""Build a conservative candidate pool from DVIDS video round 4."""

from pathlib import Path

import build_independent_sources_v7_candidate_pool as base


ROOT = Path(__file__).resolve().parents[1]
base.VIDEO_DIR = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round4" / "videos"
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round4_candidate_pool"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round4_candidate_pool"
base.CLASS_NAMES = {
    1: "passive_like_staged_victim_candidate",
    2: "water_activity_hard_negative",
    3: "ambiguous_rescue_context_excluded",
}

I = base.Interval
S = base.Source
P = "quarter-second review confirms a clearly supported supine, submerged, or limp-looking staged victim"
H = "reviewed active swimming, water-survival exercise, or non-passive rescue lookalike"
A = "rescue context present but posture, support, or voluntary activity is not consistently clear enough for a passive label"

base.SOURCES = (
    S(
        "DOD_100778055",
        285889,
        "Sink or Swim: Becoming a Marine Corps Instructor of Water Survival",
        "https://www.dvidshub.net/video/285889/sink-swim-becoming-marine-corps-instructor-water-survival",
        "2013-04-03",
        "Camp Johnson, North Carolina, United States",
        "MCIWS_CampJohnson_2013",
        (
            I(24.75, 27.25, 4.0, 1, P),
            I(39.00, 44.00, 4.0, 1, P),
            I(51.75, 55.50, 4.0, 1, P),
            I(62.00, 66.25, 4.0, 1, P),
            I(74.50, 78.75, 4.0, 1, P),
            I(79.00, 85.00, 4.0, 1, P),
            I(3.00, 4.00, 2.0, 2, H),
            I(28.00, 32.00, 1.0, 2, H),
            I(87.00, 103.00, 1.0, 2, H),
            I(23.00, 23.50, 4.0, 3, A),
            I(107.00, 110.50, 2.0, 3, A),
        ),
    ),
    S(
        "DOD_102518540",
        409592,
        "Marines Begin MCIWS Course",
        "https://www.dvidshub.net/video/409592/marines-begin-mciws-course",
        "2015-06-08",
        "San Diego, California, United States",
        "MCIWS_Miramar_2015",
        (
            I(63.50, 67.25, 4.0, 1, P),
            I(70.50, 72.50, 4.0, 1, P),
            I(30.50, 39.50, 1.0, 2, H),
            I(53.50, 56.00, 2.0, 2, H),
            I(78.75, 80.50, 2.0, 2, H),
            I(56.25, 59.25, 2.0, 3, A),
        ),
    ),
    S(
        "DOD_101595695",
        336434,
        "31st MEU Marines learn to teach during MCIWS instructor course",
        "https://www.dvidshub.net/video/336434/31st-meu-marines-learn-teach-during-mciws-instructor-course",
        "2014-05-12",
        "Okinawa, Japan",
        "MCIWS_Okinawa_2014_Wright",
        (
            I(8.00, 24.00, 1.0, 2, H),
            I(34.00, 41.00, 1.0, 2, H),
            I(49.00, 51.75, 1.0, 2, H),
            I(56.25, 61.00, 1.0, 2, H),
            I(52.00, 56.00, 2.0, 3, A),
        ),
    ),
    S(
        "DOD_107551964",
        731960,
        "A Day In The Life - MCIWS",
        "https://www.dvidshub.net/video/731960/day-life-mciws",
        "2019-12-15",
        "Camp Lejeune, North Carolina, United States",
        "MCIWS_CampLejeune_2019",
        (
            I(16.00, 30.00, 1.0, 2, H),
            I(36.00, 57.00, 1.0, 2, H),
        ),
    ),
)


if __name__ == "__main__":
    raise SystemExit(base.main())
