"""Download and provenance-freeze one independent DVIDS rescue candidate."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "iwakuni_rescue_candidate"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "iwakuni_rescue_candidate"
SOURCE = {
    "stem": "DOD_104588963",
    "video_id": 537776,
    "title": "Japanese service members dive into water survival, rescue tactics - B-Roll",
    "page_url": (
        "https://www.dvidshub.net/video/537776/"
        "japanese-service-members-dive-into-water-survival-rescue-tactics-b-roll"
    ),
    "production_group": "Iwakuni_JointWaterRescue_2017",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Iwakuni candidate output exists; refusing to overwrite")
    OUTPUT.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    request = urllib.request.Request(SOURCE["page_url"], headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        page = response.read()
    text = page.decode("utf-8", errors="replace")
    if "PUBLIC DOMAIN" not in text.upper() or SOURCE["stem"] not in text:
        raise RuntimeError("Rights or identifier verification failed")
    urls = re.findall(r'https://[^"\']+\.mp4(?:\?[^"\']*)?', text)
    if not urls:
        raise RuntimeError("No embedded MP4 found")
    media_url = urls[0].replace("&amp;", "&")
    page_path = OUTPUT / f'{SOURCE["stem"]}.html'
    video_path = OUTPUT / f'{SOURCE["stem"]}.mp4'
    page_path.write_bytes(page)
    subprocess.run(
        ["curl.exe", "-fL", "--retry", "3", "--retry-delay", "2", "-o", str(video_path), media_url],
        check=True,
    )
    if video_path.stat().st_size < 1024 * 1024:
        raise RuntimeError("Downloaded video is unexpectedly small")
    manifest = {
        **SOURCE,
        "media_url": media_url,
        "rights_page_marking": "PUBLIC DOMAIN",
        "rights_notice_url": "https://www.dvidshub.net/about/copyright",
        "local_page_html": page_path.relative_to(ROOT).as_posix(),
        "local_video": video_path.relative_to(ROOT).as_posix(),
        "bytes": video_path.stat().st_size,
        "page_sha256": sha256(page_path),
        "video_sha256": sha256(video_path),
        "training_status": "downloaded_not_reviewed_not_labeled_not_trained",
    }
    (REPORT / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
