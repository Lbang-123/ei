#!/usr/bin/env python3
"""Archive and download two further public-domain DVIDS water-rescue videos."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round3"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round3"

SOURCES = (
    {
        "stem": "DOD_103167486",
        "video_id": 456378,
        "title": "Marine Combat Instructor of Water Survival Training",
        "page_url": "https://www.dvidshub.net/video/456378/marine-combat-instructor-water-survival-training",
        "media_url": "https://d34w7g4gy10iej.cloudfront.net/video/1603/DOD_103167486/DOD_103167486-1024x576-1769k.mp4",
        "production_group": "MCIWS_ParrisIsland_2016",
    },
    {
        "stem": "DOD_102093126",
        "video_id": 375177,
        "title": "Marines Train in Scout Swimmers Course",
        "page_url": "https://www.dvidshub.net/video/375177/marines-train-scout-swimmers-course",
        "media_url": "https://d34w7g4gy10iej.cloudfront.net/video/1411/DOD_102093126/DOD_102093126-1024x576-1769k.mp4",
        "production_group": "ScoutSwimmer_Okinawa_2014",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    manifest_path = REPORT / "source_manifest.json"
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("round-3 video acquisition outputs already exist; refusing to overwrite")
    (OUTPUT / "videos").mkdir(parents=True)
    (OUTPUT / "pages").mkdir(parents=True)
    REPORT.mkdir(parents=True)
    manifest: list[dict[str, object]] = []
    for source in SOURCES:
        request = urllib.request.Request(str(source["page_url"]), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            page = response.read()
        page_text = page.decode("utf-8", errors="replace")
        if "PUBLIC DOMAIN" not in page_text.upper():
            raise ValueError(f'public-domain marking missing: {source["page_url"]}')
        if not re.search(rf'Filename:\s*</[^>]+>\s*{re.escape(str(source["stem"]))}|{re.escape(str(source["stem"]))}', page_text):
            raise ValueError(f'expected DOD filename missing: {source["stem"]}')
        page_path = OUTPUT / "pages" / f'{source["stem"]}.html'
        page_path.write_bytes(page)
        video_path = OUTPUT / "videos" / f'{source["stem"]}.mp4'
        subprocess.run(
            ["curl.exe", "-fL", "--retry", "3", "--retry-delay", "2", "-o", str(video_path), str(source["media_url"])],
            check=True,
        )
        if video_path.stat().st_size < 1024 * 1024:
            raise ValueError(f'downloaded video is unexpectedly small: {video_path}')
        manifest.append({
            **source,
            "rights_page_marking": "PUBLIC DOMAIN",
            "rights_notice_url": "https://www.dvidshub.net/about/copyright",
            "local_page_html": page_path.relative_to(ROOT).as_posix(),
            "local_video": video_path.relative_to(ROOT).as_posix(),
            "bytes": video_path.stat().st_size,
            "sha256": sha256(video_path),
            "automatic_labeling": False,
            "review_status": "downloaded_not_yet_behavior_reviewed",
        })
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
