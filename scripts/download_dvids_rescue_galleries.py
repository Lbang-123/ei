#!/usr/bin/env python3
"""Download traceable DVIDS rescue-training galleries for data review.

Only public image pages explicitly marked PUBLIC DOMAIN are retained.  The
downloaded JPEGs are still review candidates: gallery membership or caption
keywords never become an automatic drowning label.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "_staging" / "dvids_rescue_galleries_v7"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7"

SEEDS = (
    "https://www.dvidshub.net/image/896860/keeler-lifeguards-pool-their-weight",
    "https://www.dvidshub.net/image/3277134/us-mexican-civilian-first-responders-complete-water-search-and-rescue-training",
    "https://www.dvidshub.net/image/572430/marines-train-become-lifeguards",
    "https://www.dvidshub.net/image/5748525/joint-training-exercise-mclb-barstow-pool",
    "https://www.dvidshub.net/image/5254422/saving-lives-duty-beach",
    "https://www.dvidshub.net/image/451010/advanced-water-survival-course-pushes-marines-their-limits",
    "https://www.dvidshub.net/image/2723935/ramstein-lifeguard-course-saving-lives-floats-your-boat",
)

AGENT = "Mozilla/5.0 (compatible; research dataset provenance audit)"


def fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": AGENT})
    with urlopen(request, timeout=60) as response:
        return response.read()


def text_meta(page: str, prop: str) -> str:
    patterns = (
        rf'<meta[^>]+property=["\']{re.escape(prop)}["\'][^>]+content=["\']([^"\']+)',
        rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']{re.escape(prop)}["\']',
    )
    for pattern in patterns:
        match = re.search(pattern, page, re.IGNORECASE)
        if match:
            return html.unescape(match.group(1)).strip()
    return ""


def field(page: str, label: str) -> str:
    match = re.search(
        rf"{re.escape(label)}:\s*(?:</?[^>]+>\s*)*\|?\s*([^<\r\n]+)",
        page,
        re.IGNORECASE,
    )
    return html.unescape(match.group(1)).strip() if match else ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def gallery_links(seed: str) -> list[str]:
    page = fetch(seed).decode("utf-8", errors="replace")
    links = {
        urljoin(seed, match.group(0))
        for match in re.finditer(r"/image/\d+/[a-z0-9-]+", page, re.IGNORECASE)
    }
    links.add(seed)
    return sorted(links, key=lambda value: int(re.search(r"/image/(\d+)/", value).group(1)))


def main() -> int:
    if (REPORT / "summary.json").exists():
        raise FileExistsError("completed output already exists; refusing to overwrite")
    images = OUTPUT / "images"
    pages = OUTPUT / "pages"
    images.mkdir(parents=True, exist_ok=True)
    pages.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    all_links: set[str] = set()
    seed_groups: dict[str, list[str]] = {}
    for seed in SEEDS:
        links = gallery_links(seed)
        seed_groups[seed] = links
        all_links.update(links)
        time.sleep(0.15)

    rows: list[dict[str, str | int]] = []
    rejected: list[dict[str, str]] = []
    for page_url in sorted(all_links, key=lambda value: int(re.search(r"/image/(\d+)/", value).group(1))):
        photo_id = int(re.search(r"/image/(\d+)/", page_url).group(1))
        raw = fetch(page_url)
        page = raw.decode("utf-8", errors="replace")
        (pages / f"{photo_id}.html").write_bytes(raw)
        if not re.search(r"PUBLIC\s+DOMAIN", page, re.IGNORECASE):
            rejected.append({"photo_id": str(photo_id), "page_url": page_url,
                             "reason": "page_not_explicitly_marked_public_domain"})
            continue
        image_url = text_meta(page, "og:image")
        if not image_url:
            rejected.append({"photo_id": str(photo_id), "page_url": page_url,
                             "reason": "missing_og_image"})
            continue
        image_url = re.sub(r"/(?:1000|2000)w_q95\.jpg$", "/2000w_q95.jpg", image_url)
        image_path = images / f"DVIDS_{photo_id}.jpg"
        image_path.write_bytes(fetch(image_url))
        if image_path.stat().st_size < 20_000:
            raise ValueError(f"implausibly small image: {image_path}")
        rows.append({
            "photo_id": photo_id,
            "title": text_meta(page, "og:title"),
            "caption": text_meta(page, "og:description"),
            "page_url": page_url,
            "image_url": image_url,
            "date_taken": field(page, "Date Taken"),
            "virin": field(page, "VIRIN"),
            "resolution_reported": field(page, "Resolution"),
            "rights_page_marking": "PUBLIC DOMAIN",
            "rights_notice_url": "https://www.dvidshub.net/about/copyright",
            "local_image": image_path.relative_to(ROOT).as_posix(),
            "local_page_html": (pages / f"{photo_id}.html").relative_to(ROOT).as_posix(),
            "bytes": image_path.stat().st_size,
            "sha256": sha256(image_path),
            "label_status": "unlabeled_review_candidate",
        })
        time.sleep(0.15)

    fields = list(rows[0])
    with (REPORT / "source_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (REPORT / "rejections.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["photo_id", "page_url", "reason"])
        writer.writeheader()
        writer.writerows(rejected)
    summary = {
        "status": "downloaded_unlabeled_review_candidates",
        "seed_galleries": len(SEEDS),
        "unique_image_pages_discovered": len(all_links),
        "public_domain_images_downloaded": len(rows),
        "rejected_pages": len(rejected),
        "rights_notice_url": "https://www.dvidshub.net/about/copyright",
        "automatic_labeling": False,
        "seed_gallery_sizes": {seed: len(links) for seed, links in seed_groups.items()},
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
