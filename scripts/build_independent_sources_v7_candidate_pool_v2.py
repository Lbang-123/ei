#!/usr/bin/env python3
"""Build the behavior-rechecked independent-source video pool (v2).

This wrapper deliberately reuses the audited extraction/deduplication pipeline
while replacing the interval table.  Previously optimistic rescue intervals
are now routed to an excluded ambiguity class instead of passive candidates.
"""

from pathlib import Path

import build_independent_sources_v7_candidate_pool as base


ROOT = Path(__file__).resolve().parents[1]
base.OUTPUT = ROOT / "datasets" / "_staging" / "independent_sources_v7_candidate_pool_v2"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "independent_sources_v7_candidate_pool_v2"
base.CLASS_NAMES = {
    1: "passive_like_staged_victim_candidate",
    2: "water_activity_hard_negative",
    3: "ambiguous_rescue_context_excluded",
}

I = base.Interval
S = base.Source
P = "visually reviewed, fully supported or limp-looking staged victim sequence"
H = "reviewed active swimming, survival, floating, or rescue lookalike"
A = "rescue context present but visible behavior/equipment is not a high-confidence passive case"

base.SOURCES = (
    S("DOD_101673308", 338216, "MCIWS Course Pool Rescues",
      "https://www.dvidshub.net/video/338216/mciws-course-pool-rescues",
      "2014-05-08", "Camp Hansen, Okinawa, Japan", "MCIWS_Okinawa_2014",
      (I(41.5, 46.75, 4.0, 1, P), I(6.0, 16.0, 1.0, 2, H), I(26.5, 40.5, 1.0, 2, H),
       I(47.0, 59.5, 1.0, 2, H), I(64.0, 83.0, 1.0, 2, H), I(89.0, 113.0, 1.0, 2, H),
       I(119.0, 126.0, 1.0, 2, H))),
    S("DOD_107754448", 745715, "Marine Corps Instructor of Water Survival Course",
      "https://www.dvidshub.net/video/745715/marine-corps-instructor-water-survival-course",
      "2020-03-19", "Parris Island, South Carolina, United States", "MCIWS_ParrisIsland_2020",
      (I(40.0, 45.75, 4.0, 1, P), I(57.75, 62.75, 4.0, 1, P), I(0.5, 16.0, 1.0, 2, H),
       I(23.5, 25.5, 1.0, 2, H), I(30.5, 38.0, 1.0, 2, H), I(46.5, 50.0, 1.0, 2, H),
       I(68.0, 76.0, 1.0, 2, H))),
    S("DOD_110062900", 909354, "Lifeguard Spotlight",
      "https://www.dvidshub.net/video/909354/lifeguard-spotlight",
      "2023-12-10", "Camp Foster, Okinawa, Japan", "Lifeguard_Okinawa_2023",
      (I(29.0, 33.25, 4.0, 1, P), I(10.0, 16.0, 1.0, 2, H), I(25.25, 28.75, 2.0, 2, H))),
    S("DOD_110544489", 935730, "Marine Corps Instructor Water Survival Course",
      "https://www.dvidshub.net/video/935730/marine-corps-instructor-water-survival-course",
      "2024-08-29", "Parris Island, South Carolina, United States", "MCIWS_ParrisIsland_2024",
      (I(33.75, 38.0, 4.0, 1, P), I(77.75, 79.5, 4.0, 1, P), I(82.0, 83.75, 4.0, 1, P),
       I(122.25, 123.75, 4.0, 1, P), I(5.0, 10.0, 1.0, 2, H), I(14.75, 26.0, 1.0, 2, H),
       I(45.75, 49.0, 1.0, 2, H), I(64.0, 73.0, 1.0, 2, H), I(85.0, 95.0, 1.0, 2, H),
       I(124.0, 126.0, 1.0, 2, H), I(29.997, 33.5, 2.0, 3, A), I(44.75, 45.5, 2.0, 3, A),
       I(80.0, 81.75, 2.0, 3, A))),
    S("DOD_111248665", 974586, "Marines and Sailors Conduct MCIWS Course 6-25",
      "https://www.dvidshub.net/video/974586/marines-and-sailors-conduct-mciws-course-6-25",
      "2025-08-01", "Miramar and Coronado, California, United States", "MCIWS_California_2025",
      (I(8.0, 33.0, 1.0, 2, H),)),
    S("DOD_102129639", 379443, "Marine Corps Instructor for Water Survival Course",
      "https://www.dvidshub.net/video/379443/marine-corps-instructor-water-survival-course",
      "2012-09-01", "Camp Johnson, North Carolina, United States", "MCIWS_CampJohnson_2012",
      (I(9.0, 16.0, 1.0, 2, H), I(23.0, 58.0, 1.0, 2, H), I(69.0, 82.0, 1.0, 2, H),
       I(90.0, 99.0, 1.0, 2, H), I(108.0, 123.0, 1.0, 2, H), I(130.0, 150.0, 1.0, 2, H),
       I(156.0, 160.0, 1.0, 2, H), I(173.0, 201.0, 1.0, 2, H), I(218.0, 227.0, 1.0, 2, H),
       I(230.0, 234.0, 1.0, 2, H))),
    S("DOD_111025212", 964270, "Water Survival Advanced Course",
      "https://www.dvidshub.net/video/964270/water-survival-advanced-course",
      "2025-05-01", "Camp Pendleton, California, United States", "WaterSurvival_Pendleton_2025",
      (I(10.0, 39.0, 1.0, 2, H), I(47.0, 58.0, 1.0, 2, H), I(90.0, 106.0, 1.0, 2, H),
       I(40.0, 46.0, 2.0, 3, A), I(83.0, 89.0, 2.0, 3, A))),
    S("DOD_103130960", 454490, "New Lessons for Lifeguards",
      "https://www.dvidshub.net/video/454490/new-lessons-lifeguards",
      "2016-03-01", "South Korea", "Lifeguard_Korea_2016", (I(75.0, 80.0, 1.0, 2, H),)),
    S("DOD_102006411", 364098, "Broll of Search and Rescue Training",
      "https://www.dvidshub.net/video/364098/broll-search-and-rescue-training",
      "2014-09-25", "Sasebo, Nagasaki, Japan", "SAR_Sasebo_2014",
      (I(30.0, 60.0, 1.0, 2, H), I(120.0, 160.0, 1.0, 2, H), I(192.0, 199.0, 1.0, 2, H),
       I(110.0, 119.0, 1.0, 3, A), I(164.0, 190.0, 1.0, 3, A), I(200.0, 241.0, 1.0, 3, A))),
    S("DOD_110754889", 948430, "Marine Corps Water Survival School conducts training event",
      "https://www.dvidshub.net/video/948430/marine-corps-water-survival-school-conducts-training-event",
      "2024-09-19", "Camp Lejeune, North Carolina, United States", "MCWSS_Lejeune_2024",
      (I(0.0, 52.0, 1.0, 2, H), I(54.0, 64.0, 1.0, 2, H), I(215.0, 255.0, 1.0, 2, H))),
    S("DOD_110872164", 955796, "Marine Corps Instructors of Water Survival Week One B-Roll",
      "https://www.dvidshub.net/video/955796/marine-corps-instructors-water-survival-week-one-b-roll",
      "2025-03-06", "Camp Johnson, North Carolina, United States", "MCWSS_CampJohnson_2025",
      (I(37.0, 45.0, 1.0, 2, H), I(60.0, 78.0, 1.0, 2, H), I(90.0, 145.0, 1.0, 2, H),
       I(160.0, 180.0, 1.0, 2, H))),
)


if __name__ == "__main__":
    raise SystemExit(base.main())
