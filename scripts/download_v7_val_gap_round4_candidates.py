"""Acquire independently produced, public-domain DVIDS videos for the v7 validation gap.

This is acquisition only: no frames are labeled, merged, or used for training here.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "v7_val_gap_round4_candidates"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_val_gap_round4_candidates"

# Each record is a distinct capture date/location/producing unit.  Existing v6/v7
# sources are deliberately excluded; later collision audit is still mandatory.
SOURCES = (
    ("DOD_111701611", 1006747, "Water Survival Training", "Texas water-survival 2026"),
    ("DOD_110064108", 909463, "Water Survival Training", "Japan water-survival 2024"),
    ("DOD_108498101", 809253, "Water survival course", "Nebraska water-survival 2021"),
    ("DOD_107107399", 702043, "Water Survival Course", "Fort Bragg water-survival 2019"),
    ("DOD_106878842", 688202, "Water Survival Training", "Schofield water-survival 2019"),
    ("DOD_106875286", 688002, "Water Survival Training", "Colorado Springs water-survival 2019"),
    ("DOD_106142396", 634535, "Water Survival Training", "Zama water-survival 2018"),
    ("DOD_104981317", 559276, "Water Survival Training", "Albuquerque water-survival 2017"),
    ("DOD_104496344", 532709, "Water Survival Training", "Holloman water-survival 2017"),
    ("DOD_103071735", 451545, "Water Survival Training", "Ellsworth water-survival 2015"),
    ("DOD_102514554", 409371, "GTMO Water Survival", "Guantanamo water-survival 2015"),
    ("DOD_101756637", 345066, "Water Survival Class", "Fort Stewart water-survival 2014"),
    ("DOD_101098931", 320515, "Water Survival Refresher", "Minnesota water-survival 2014"),
    ("DOD_100788229", 287058, "Water Survival Training", "Fort Bliss water-survival 2013"),
    ("DOD_111533749", 996682, "Combat Water Survival Training (B-Roll)", "Georgia water-survival 2026"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def fetch_page(url: str) -> bytes:
    """Fetch a DVIDS page with bounded retries for transient CDN failures."""
    last_error: Exception | None = None
    for attempt in range(1, 7):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except Exception as error:  # urllib exposes several transient exception classes
            last_error = error
            if attempt == 6:
                break
            print(f"retrying page {url} ({attempt}/6): {error}", flush=True)
            time.sleep(attempt * 3)
    raise RuntimeError(f"Unable to fetch source page after retries: {url}") from last_error


def main() -> None:
    if (REPORT / "source_manifest.json").exists():
        raise FileExistsError("Round-4 source manifest exists; refusing to overwrite a completed acquisition")
    pages = OUTPUT / "pages"
    videos = OUTPUT / "videos"
    pages.mkdir(parents=True, exist_ok=True)
    videos.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest = []

    for stem, video_id, title, production_group in SOURCES:
        page_url = f"https://www.dvidshub.net/video/{video_id}"
        page = fetch_page(page_url)
        text = page.decode("utf-8", errors="replace")
        if "PUBLIC DOMAIN" not in text.upper():
            raise RuntimeError(f"Public-domain marking absent: {page_url}")
        if stem not in text:
            raise RuntimeError(f"Expected DOD identifier absent: {page_url}")
        media_urls = [url.replace("&amp;", "&") for url in re.findall(r'https://[^"\']+\.mp4(?:\?[^"\']*)?', text)]
        if not media_urls:
            raise RuntimeError(f"No embedded MP4 found: {page_url}")
        page_path = pages / f"{stem}.html"
        video_path = videos / f"{stem}.mp4"
        page_path.write_bytes(page)
        if not video_path.exists():
            subprocess.run(
                [
                    "curl.exe", "-fL", "--retry", "8", "--retry-all-errors", "--retry-delay", "2",
                    "--connect-timeout", "30", "--ssl-no-revoke", "-o", str(video_path), media_urls[0],
                ],
                check=True,
            )
        else:
            print(f"reusing completed {stem}", flush=True)
        if video_path.stat().st_size < 1024 * 1024:
            raise RuntimeError(f"Downloaded video is unexpectedly small: {video_path}")
        manifest.append(
            {
                "stem": stem,
                "video_id": video_id,
                "title": title,
                "page_url": page_url,
                "media_url": media_urls[0],
                "production_group": production_group,
                "rights_page_marking": "PUBLIC DOMAIN",
                "rights_notice_url": "https://www.dvidshub.net/about/copyright",
                "local_page_html": page_path.relative_to(ROOT).as_posix(),
                "local_video": video_path.relative_to(ROOT).as_posix(),
                "page_sha256": sha256(page_path),
                "video_sha256": sha256(video_path),
                "bytes": video_path.stat().st_size,
                "selection_reason": "candidate for crowded-pool, small-target passive-drowning validation gap",
                "training_status": "downloaded_not_reviewed_not_labeled_not_trained",
            }
        )
        print(f"downloaded {stem}", flush=True)
    (REPORT / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
