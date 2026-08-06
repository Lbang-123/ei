#!/usr/bin/env python3
"""Audit one additional S3T passive-victim compilation without double counting.

DOD_107731119 is downloaded and retained for provenance review but excluded
because it is embedded in DOD_107731122.  The standard candidate-pool pipeline
still compares the retained compilation against v6, locked confirmation data,
and the earlier S3T candidate pool.
"""

import json
from pathlib import Path

import build_independent_sources_v7_candidate_pool as base


ROOT = Path(__file__).resolve().parents[1]
base.VIDEO_DIR = ROOT / "datasets" / "_staging" / "dvids_s3t_passive_round2" / "videos"
base.OUTPUT = ROOT / "datasets" / "_staging" / "dvids_s3t_passive_round2_candidate_pool"
base.REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_s3t_passive_round2_candidate_pool"
base.CLASS_NAMES = {1: "passive_like_staged_victim_candidate"}

I = base.Interval
S = base.Source
P = "DVIDS description identifies a passive victim; reviewed footage shows a face-down or fully supported staged victim"

base.SOURCES = (
    S(
        "DOD_107731122",
        743307,
        "Swim Survival Skills Training (S3T) - Conduct Buddy Assist - Whole Video",
        "https://www.dvidshub.net/video/743307/swim-survival-skills-training-s3t-conduct-buddy-assist-whole-video",
        "2020-01-01",
        "United States",
        "S3T_MarineFamilyPrograms_2020",
        (
            I(24.0, 36.0, 4.0, 1, P),
            I(38.0, 60.0, 5.0, 1, P),
        ),
    ),
)


def main() -> int:
    result = base.main()
    summary_path = base.REPORT / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["downloaded_but_excluded_sources"] = {
        "DOD_107731119": "exact component sequence embedded in DOD_107731122; excluded to prevent double counting"
    }
    summary["production_group_overlap_note"] = (
        "This source belongs to the same S3T 2020 production as the earlier DVIDS candidate pool and is not a new independent production."
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
