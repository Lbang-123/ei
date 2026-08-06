"""Download independent public-domain DVIDS videos for the val coverage gap."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_val_gap_candidates"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_val_gap_candidates"
SOURCES = (
    {
        "stem": "DOD_111666154",
        "video_id": 1004557,
        "title": "Jungle Students Begin Water Survival Training in Panama",
        "page_url": "https://www.dvidshub.net/video/1004557/jungle-students-begin-water-survival-training-panama",
        "production_group": "JOTC_Panama_2026",
    },
    {
        "stem": "DOD_110807478",
        "video_id": 952045,
        "title": "Water Survival Training - Backbone University",
        "page_url": "https://www.dvidshub.net/video/952045/water-survival-training-backbone-university",
        "production_group": "BackboneUniversity_Korea_2025",
    },
    {
        "stem": "DOD_100763030",
        "video_id": 284188,
        "title": "Aquaticus Supervivo - From the Water, Survive",
        "page_url": "https://www.dvidshub.net/video/284188/aquaticus-supervivo-from-the-water-survive",
        "production_group": "MCWSS_CampJohnson_2013_Aquaticus",
    },
    {
        "stem": "DOD_109747378",
        "video_id": 889462,
        "title": "Iowa Guard members conduct combat water survival training",
        "page_url": "https://www.dvidshub.net/video/889462/iowa-guard-members-conduct-combat-water-survival-training",
        "production_group": "IowaCWST_2023_Monio",
    },
    {
        "stem": "DOD_109697644",
        "video_id": 886483,
        "title": "Iowa Guard Soldiers conduct combat water survival training",
        "page_url": "https://www.dvidshub.net/video/886483/iowa-guard-soldiers-conduct-combat-water-survival-training",
        "production_group": "IowaCWST_2023_Oliver",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Val-gap acquisition outputs already exist; refusing to overwrite")
    video_dir = OUTPUT / "videos"
    page_dir = OUTPUT / "pages"
    video_dir.mkdir(parents=True)
    page_dir.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    manifest = []
    for source in SOURCES:
        request = urllib.request.Request(
            source["page_url"], headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            page = response.read()
        text = page.decode("utf-8", errors="replace")
        if "PUBLIC DOMAIN" not in text.upper():
            raise RuntimeError(f'Public-domain marking absent: {source["page_url"]}')
        if source["stem"] not in text:
            raise RuntimeError(f'Expected DOD identifier absent: {source["stem"]}')
        media_urls = re.findall(r'https://[^"\']+\.mp4(?:\?[^"\']*)?', text)
        media_urls = [url.replace("&amp;", "&") for url in media_urls]
        if not media_urls:
            raise RuntimeError(f'No embedded MP4 found: {source["page_url"]}')
        media_url = media_urls[0]

        page_path = page_dir / f'{source["stem"]}.html'
        page_path.write_bytes(page)
        video_path = video_dir / f'{source["stem"]}.mp4'
        subprocess.run(
            [
                "curl.exe",
                "-fL",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "-o",
                str(video_path),
                media_url,
            ],
            check=True,
        )
        if video_path.stat().st_size < 1024 * 1024:
            raise RuntimeError(f"Downloaded video is unexpectedly small: {video_path}")
        manifest.append(
            {
                **source,
                "media_url": media_url,
                "rights_page_marking": "PUBLIC DOMAIN",
                "rights_notice_url": "https://www.dvidshub.net/about/copyright",
                "local_page_html": page_path.relative_to(ROOT).as_posix(),
                "local_video": video_path.relative_to(ROOT).as_posix(),
                "bytes": video_path.stat().st_size,
                "sha256": sha256(video_path),
                "selection_reason": "independent crowded-pool/water-survival coverage candidate",
                "training_status": "downloaded_not_reviewed_not_labeled_not_trained",
            }
        )
    (REPORT / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
