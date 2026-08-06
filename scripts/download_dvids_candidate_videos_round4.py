#!/usr/bin/env python3
"""Archive and download four additional public-domain DVIDS MCIWS videos."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round4"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round4"

SOURCES = (
    {
        "stem": "DOD_100778055",
        "video_id": 285889,
        "title": "Sink or Swim: Becoming a Marine Corps Instructor of Water Survival",
        "page_url": "https://www.dvidshub.net/video/285889/sink-swim-becoming-marine-corps-instructor-water-survival",
        "media_url": "https://d34w7g4gy10iej.cloudfront.net/video/1304/DOD_100778055/DOD_100778055-720x406-800k.mp4",
        "production_group": "MCIWS_CampJohnson_2013",
    },
    {
        "stem": "DOD_107551964",
        "video_id": 731960,
        "title": "A Day In The Life - MCIWS",
        "page_url": "https://www.dvidshub.net/video/731960/day-life-mciws",
        "media_url": "https://d34w7g4gy10iej.cloudfront.net/video/1912/DOD_107551964/DOD_107551964-1024x576-1769k.mp4",
        "production_group": "MCIWS_CampLejeune_2019",
    },
    {
        "stem": "DOD_102518540",
        "video_id": 409592,
        "title": "Marines Begin MCIWS Course",
        "page_url": "https://www.dvidshub.net/video/409592/marines-begin-mciws-course",
        "media_url": "https://d34w7g4gy10iej.cloudfront.net/video/1506/DOD_102518540/DOD_102518540-1024x576-1769k.mp4",
        "production_group": "MCIWS_Miramar_2015",
    },
    {
        "stem": "DOD_101595695",
        "video_id": 336434,
        "title": "31st MEU Marines learn to teach during MCIWS instructor course",
        "page_url": "https://www.dvidshub.net/video/336434/31st-meu-marines-learn-teach-during-mciws-instructor-course",
        "media_url": "https://d34w7g4gy10iej.cloudfront.net/video/1405/DOD_101595695/DOD_101595695-720x406-800k.mp4",
        "production_group": "MCIWS_Okinawa_2014_Wright",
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
        raise FileExistsError("round-4 video acquisition outputs already exist; refusing to overwrite")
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
        if not re.search(re.escape(str(source["stem"])), page_text):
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
