#!/usr/bin/env python3
"""Stage traceable passive-drowning still candidates for manual review only.

The downloader is deliberately isolated from all train/validation/test data.  It
downloads only the explicitly enumerated public-source candidates, preserves
their source pages, verifies the rights text visible on those pages, and emits
provenance manifests.  No candidate receives an automatic class label and no
dataset split is modified.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "datasets" / "_staging" / "v8_passive_still_candidates"
REPORT = ROOT / "reports" / "data_expansion_v8_review" / "public_still_candidates"

PAGES = STAGING / "pages"
IMAGES = STAGING / "images"

USER_AGENT = "drowning-dataset-provenance-audit/1.0 (+manual-review-only)"
RIGHTS_NOTICE_URL = "https://www.dvidshub.net/about/copyright"

DVIDS_TARGETS = (
    {
        "source_id": "1062508",
        "page_url": (
            "https://www.dvidshub.net/image/1062508/"
            "search-and-rescue-swimmer-petty-officer-training-course"
        ),
    },
    {
        "source_id": "1062509",
        "page_url": (
            "https://www.dvidshub.net/image/1062509/"
            "search-and-rescue-swimmer-petty-officer-training-course"
        ),
    },
    {
        "source_id": "2821678",
        "page_url": "https://www.dvidshub.net/image/2821678/emt-rodeo-2016",
    },
    {
        "source_id": "2821681",
        "page_url": "https://www.dvidshub.net/image/2821681/emt-rodeo-2016",
    },
    {
        "source_id": "3095234",
        "page_url": "https://www.dvidshub.net/image/3095234/sar-limited-training-team",
    },
    {
        "source_id": "3095236",
        "page_url": "https://www.dvidshub.net/image/3095236/sar-limited-training-team",
    },
    {
        "source_id": "4039567",
        "page_url": "https://www.dvidshub.net/image/4039567/advanced-swim-qualification",
    },
)

WIKIMEDIA_TARGET = {
    "source_id": "WIKIMEDIA_Shallow_Water_Blackout",
    "page_url": "https://commons.wikimedia.org/wiki/File:Shallow_Water_Blackout.jpg",
    "image_url": (
        "https://upload.wikimedia.org/wikipedia/commons/6/6c/"
        "Shallow_Water_Blackout.jpg"
    ),
}

MANIFEST_FIELDS = (
    "source_id",
    "source_type",
    "status",
    "title",
    "caption",
    "page_url",
    "page_final_url",
    "og_image_url",
    "image_url",
    "image_final_url",
    "image_variant",
    "rights_page_marking",
    "license",
    "rights_notice_url",
    "rights_verified",
    "reported_resolution",
    "actual_width",
    "actual_height",
    "image_format",
    "content_type",
    "bytes",
    "sha256",
    "page_sha256",
    "local_image",
    "local_page_html",
    "existing_source_manifest_hits",
    "automatic_labeling",
    "label_status",
    "manual_review_required",
    "eligible_for_training",
    "error",
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def fetch(session: requests.Session, url: str, *, attempts: int = 5) -> tuple[bytes, str, str]:
    """Fetch a public URL without authentication and return bytes/type/final URL."""

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = session.get(url, timeout=(20, 90), allow_redirects=True)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip()
            return response.content, content_type, response.url
        except requests.RequestException as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"failed to fetch after {attempts} attempts: {url}") from last_error


def meta_content(page: str, key: str) -> str:
    patterns = (
        rf'<meta[^>]+property=["\']{re.escape(key)}["\'][^>]+content=["\']([^"\']+)',
        rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']{re.escape(key)}["\']',
        rf'<meta[^>]+name=["\']{re.escape(key)}["\'][^>]+content=["\']([^"\']+)',
        rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']{re.escape(key)}["\']',
    )
    for pattern in patterns:
        match = re.search(pattern, page, flags=re.IGNORECASE)
        if match:
            return html.unescape(match.group(1)).strip()
    return ""


def plain_text(page: str) -> str:
    without_scripts = re.sub(
        r"<script\b[^>]*>[\s\S]*?</script>|<style\b[^>]*>[\s\S]*?</style>",
        " ",
        page,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", without_scripts))).strip()


def reported_resolution(page: str) -> str:
    match = re.search(
        r"Resolution:\s*(?:</?[^>]+>\s*)*\|?\s*([0-9]+\s*x\s*[0-9]+)",
        page,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", "", match.group(1)) if match else ""


def image_properties(payload: bytes) -> tuple[int, int, str]:
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        image_format = image.format or ""
        image.verify()
    return width, height, image_format


def dvids_2000w_url(og_image_url: str, source_id: str) -> str:
    absolute = urljoin("https://www.dvidshub.net/", og_image_url)
    parsed = urlsplit(absolute)
    if not parsed.hostname or not parsed.hostname.lower().endswith("cloudfront.net"):
        raise ValueError(f"unexpected DVIDS og:image host: {parsed.hostname!r}")
    if "/thumbs/photos/" not in parsed.path or f"/{source_id}/" not in parsed.path:
        raise ValueError(f"unexpected DVIDS og:image path for {source_id}: {parsed.path}")
    path = re.sub(r"/[^/]+$", "/2000w_q95.jpg", parsed.path)
    return urlunsplit((parsed.scheme or "https", parsed.netloc, path, "", ""))


def find_existing_source_manifest_hits(
    identifiers: list[str],
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    hits = {identifier: [] for identifier in identifiers}
    scanned: list[str] = []
    excluded_locked_or_test: list[str] = []
    report_manifest = (REPORT / "source_manifest.csv").resolve()
    for path in sorted(ROOT.rglob("source_manifest.csv")):
        if path.resolve() == report_manifest:
            continue
        relative_path = path.relative_to(ROOT)
        normalized_parts = [part.lower() for part in relative_path.parts]
        if any(
            "locked" in part
            or part == "test"
            or part == "tests"
            or part.startswith("test_")
            or part.endswith("_test")
            for part in normalized_parts
        ):
            excluded_locked_or_test.append(relative_path.as_posix())
            continue
        scanned.append(relative(path))
        try:
            content = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        content_lower = content.lower()
        for identifier in identifiers:
            if identifier.lower() in content_lower:
                hits[identifier].append(relative(path))
    return hits, scanned, excluded_locked_or_test


def empty_row(source_id: str, source_type: str, page_url: str, hits: list[str]) -> dict[str, object]:
    row: dict[str, object] = {field: "" for field in MANIFEST_FIELDS}
    row.update(
        {
            "source_id": source_id,
            "source_type": source_type,
            "status": "pending",
            "page_url": page_url,
            "existing_source_manifest_hits": json.dumps(hits, ensure_ascii=False),
            "automatic_labeling": False,
            "label_status": "unlabeled_review_candidate",
            "manual_review_required": True,
            "eligible_for_training": False,
        }
    )
    return row


def download_dvids(
    session: requests.Session,
    target: dict[str, str],
    existing_hits: list[str],
) -> dict[str, object]:
    source_id = target["source_id"]
    row = empty_row(source_id, "DVIDS_still", target["page_url"], existing_hits)
    if existing_hits:
        row.update(
            status="skipped_existing_source_manifest",
            error="candidate identifier already occurs in an existing source_manifest.csv",
        )
        return row

    page_path = PAGES / f"DVIDS_{source_id}.html"
    try:
        page_bytes, page_type, page_final_url = fetch(session, target["page_url"])
        page_path.write_bytes(page_bytes)
        page = page_bytes.decode("utf-8", errors="replace")
        normalized = plain_text(page)
        row.update(
            page_final_url=page_final_url,
            page_sha256=sha256_bytes(page_bytes),
            local_page_html=relative(page_path),
        )
        if "PUBLIC DOMAIN" not in normalized.upper():
            raise ValueError("DVIDS page is not explicitly marked PUBLIC DOMAIN")

        og_image_url = meta_content(page, "og:image")
        if not og_image_url:
            raise ValueError("DVIDS page has no og:image metadata")
        image_url = dvids_2000w_url(og_image_url, source_id)
        image_bytes, content_type, image_final_url = fetch(session, image_url)
        if not content_type.startswith("image/"):
            raise ValueError(f"unexpected image content type: {content_type or '(missing)'}")
        width, height, image_format = image_properties(image_bytes)
        if width < 300 or height < 300 or len(image_bytes) < 20_000:
            raise ValueError(f"implausible image payload: {width}x{height}, {len(image_bytes)} bytes")

        image_path = IMAGES / f"DVIDS_{source_id}.jpg"
        image_path.write_bytes(image_bytes)
        row.update(
            status="downloaded_unlabeled_review_candidate",
            title=meta_content(page, "og:title"),
            caption=meta_content(page, "og:description"),
            og_image_url=og_image_url,
            image_url=image_url,
            image_final_url=image_final_url,
            image_variant="official_2000w_q95_derivative",
            rights_page_marking="PUBLIC DOMAIN",
            license="PUBLIC DOMAIN (subject to DVIDS copyright notice)",
            rights_notice_url=RIGHTS_NOTICE_URL,
            rights_verified=True,
            reported_resolution=reported_resolution(page),
            actual_width=width,
            actual_height=height,
            image_format=image_format,
            content_type=content_type,
            bytes=len(image_bytes),
            sha256=sha256_bytes(image_bytes),
            local_image=relative(image_path),
        )
    except Exception as error:  # each target must remain auditable even if it fails
        row["status"] = "failed"
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def download_wikimedia(
    session: requests.Session,
    target: dict[str, str],
    existing_hits: list[str],
) -> dict[str, object]:
    source_id = target["source_id"]
    row = empty_row(source_id, "Wikimedia_Commons_still", target["page_url"], existing_hits)
    if existing_hits:
        row.update(
            status="skipped_existing_source_manifest",
            error="candidate identifier already occurs in an existing source_manifest.csv",
        )
        return row

    page_path = PAGES / f"{source_id}.html"
    try:
        page_bytes, page_type, page_final_url = fetch(session, target["page_url"])
        page_path.write_bytes(page_bytes)
        page = page_bytes.decode("utf-8", errors="replace")
        normalized = plain_text(page)
        page_lower = page.lower()
        cc_verified = (
            "CREATIVE COMMONS ATTRIBUTION-SHAREALIKE 3.0" in normalized.upper()
            or "CC BY-SA 3.0" in normalized.upper()
            or "cc-by-sa-3.0" in page_lower
        )
        gfdl_verified = "GNU FREE DOCUMENTATION LICENSE" in normalized.upper() or "gfdl" in page_lower
        if not cc_verified or not gfdl_verified:
            raise ValueError(
                "Wikimedia page does not explicitly expose both CC BY-SA 3.0 and GFDL markings"
            )
        row.update(
            page_final_url=page_final_url,
            page_sha256=sha256_bytes(page_bytes),
            local_page_html=relative(page_path),
        )

        image_bytes, content_type, image_final_url = fetch(session, target["image_url"])
        if not content_type.startswith("image/"):
            raise ValueError(f"unexpected image content type: {content_type or '(missing)'}")
        width, height, image_format = image_properties(image_bytes)
        image_path = IMAGES / "WIKIMEDIA_Shallow_Water_Blackout.jpg"
        image_path.write_bytes(image_bytes)
        row.update(
            status="downloaded_unlabeled_review_candidate",
            title=meta_content(page, "og:title") or "File:Shallow Water Blackout.jpg",
            caption=(
                meta_content(page, "og:description")
                or "Staged typical found condition of a pool drowning victim."
            ),
            og_image_url=meta_content(page, "og:image"),
            image_url=target["image_url"],
            image_final_url=image_final_url,
            image_variant="wikimedia_original_file",
            rights_page_marking="CC BY-SA 3.0 / GFDL",
            license="CC BY-SA 3.0; GFDL 1.2 or later",
            rights_notice_url=target["page_url"],
            rights_verified=True,
            reported_resolution="300x450",
            actual_width=width,
            actual_height=height,
            image_format=image_format,
            content_type=content_type,
            bytes=len(image_bytes),
            sha256=sha256_bytes(image_bytes),
            local_image=relative(image_path),
        )
    except Exception as error:  # each target must remain auditable even if it fails
        row["status"] = "failed"
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def write_outputs(
    rows: list[dict[str, object]],
    scanned_manifests: list[str],
    excluded_locked_or_test_manifests: list[str],
) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)

    with (REPORT / "source_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    failures = [row for row in rows if row["status"] != "downloaded_unlabeled_review_candidate"]
    with (REPORT / "failures.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("source_id", "source_type", "status", "page_url", "error"),
        )
        writer.writeheader()
        for row in failures:
            writer.writerow({field: row[field] for field in writer.fieldnames})

    with (STAGING / "download_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    downloaded = [row for row in rows if row["status"] == "downloaded_unlabeled_review_candidate"]
    summary = {
        "status": "completed_with_failures" if failures else "completed",
        "target_count": len(rows),
        "downloaded_unlabeled_candidates": len(downloaded),
        "failed_or_skipped": len(failures),
        "dvids_downloaded": sum(row["source_type"] == "DVIDS_still" for row in downloaded),
        "wikimedia_downloaded": sum(
            row["source_type"] == "Wikimedia_Commons_still" for row in downloaded
        ),
        "source_manifest_files_scanned": len(scanned_manifests),
        "source_manifests_scanned": scanned_manifests,
        "locked_or_test_manifests_excluded_without_reading": excluded_locked_or_test_manifests,
        "automatic_labeling": False,
        "manual_review_required": True,
        "eligible_for_training": False,
        "training_run": False,
        "fixed_test_or_locked_data_accessed": False,
        "staging_directory": relative(STAGING),
        "report_directory": relative(REPORT),
        "note": (
            "Rights and provenance were verified, but content, viewpoint, identity leakage, "
            "and label suitability still require manual review."
        ),
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    PAGES.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    identifiers = [target["source_id"] for target in DVIDS_TARGETS]
    identifiers.extend(
        [
            WIKIMEDIA_TARGET["source_id"],
            "Shallow_Water_Blackout",
            "Shallow Water Blackout",
        ]
    )
    existing_hits, scanned_manifests, excluded_locked_or_test_manifests = (
        find_existing_source_manifest_hits(identifiers)
    )

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8"})

    rows: list[dict[str, object]] = []
    for target in DVIDS_TARGETS:
        rows.append(download_dvids(session, target, existing_hits[target["source_id"]]))
        time.sleep(0.2)

    wikimedia_hits = sorted(
        {
            *existing_hits[WIKIMEDIA_TARGET["source_id"]],
            *existing_hits["Shallow_Water_Blackout"],
            *existing_hits["Shallow Water Blackout"],
        }
    )
    rows.append(download_wikimedia(session, WIKIMEDIA_TARGET, wikimedia_hits))

    write_outputs(rows, scanned_manifests, excluded_locked_or_test_manifests)
    return 1 if any(row["status"] == "failed" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
