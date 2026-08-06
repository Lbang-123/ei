"""Download two additional independent public-domain val-gap candidates."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_val_gap_candidates_round2"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_val_gap_candidates_round2"
SOURCES = (
    {
        "stem": "DOD_109610642",
        "video_id": 881812,
        "title": "MCWSS Rescues",
        "page_url": "https://www.dvidshub.net/video/881812/mcwss-rescues",
        "production_group": "MCWSS_Rescues_2023",
    },
    {
        "stem": "DOD_104588963",
        "video_id": 537776,
        "title": "Japanese service members dive into water survival, rescue tactics - B-Roll",
        "page_url": "https://www.dvidshub.net/video/537776/japanese-service-members-dive-into-water-survival-rescue-tactics-b-roll",
        "production_group": "Iwakuni_JointWaterRescue_2017",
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
        raise FileExistsError("Round-2 val-gap outputs already exist; refusing to overwrite")
    videos = OUTPUT / "videos"
    pages = OUTPUT / "pages"
    videos.mkdir(parents=True)
    pages.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    manifest = []
    for source in SOURCES:
        request = urllib.request.Request(source["page_url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            page = response.read()
        text = page.decode("utf-8", errors="replace")
        if "PUBLIC DOMAIN" not in text.upper() or source["stem"] not in text:
            raise RuntimeError(f'Rights or identifier verification failed: {source["page_url"]}')
        urls = re.findall(r'https://[^"\']+\.mp4(?:\?[^"\']*)?', text)
        if not urls:
            raise RuntimeError(f'No embedded MP4: {source["page_url"]}')
        media_url = urls[0].replace("&amp;", "&")
        page_path = pages / f'{source["stem"]}.html'
        page_path.write_bytes(page)
        video_path = videos / f'{source["stem"]}.mp4'
        subprocess.run(
            ["curl.exe", "-fL", "--retry", "3", "--retry-delay", "2", "-o", str(video_path), media_url],
            check=True,
        )
        if video_path.stat().st_size < 1024 * 1024:
            raise RuntimeError(f"Video too small: {video_path}")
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
                "training_status": "downloaded_not_reviewed_not_labeled_not_trained",
            }
        )
    (REPORT / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
