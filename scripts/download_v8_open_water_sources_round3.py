#!/usr/bin/env python3
"""Download a third isolated round of traceable open-water still candidates.

The candidate list contains only Wikimedia Commons file pages found through
source-led searches for water rescue, simulated drowning victims, and
unconscious-diver drills.  Before any original media file is requested, this
script saves the official page/API metadata and a pre-download provenance table
containing the direct source URL, license, original media URL, and the
repository-provided SHA-1.  Downloaded files remain unlabeled manual-review
candidates and are never added to a dataset split or training run.

Source manifests under paths containing test, external, or locked are excluded
before they are opened.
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
from urllib.parse import quote, urlsplit

import requests
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "datasets" / "_staging" / "v8_open_water_public_candidates_round3"
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "open_water_public_candidates_round3"
)
PAGES = STAGING / "pages"
METADATA = STAGING / "metadata"
MEDIA = STAGING / "media"

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "drowning-dataset-provenance-audit/1.0 (no-login research download)"


class OriginalMediaRateLimited(RuntimeError):
    """Signal that original-media retrieval should be deferred without hammering."""

COMMONS_TARGETS = (
    {
        "source_id": "WMC_130321-N-ZK021-001",
        "title": (
            "File:U.S. Navy Logistics Specialist 3rd Class Peter Davidson, right, "
            "a search and rescue swimmer assigned to the guided missile destroyer "
            "USS Chafee (DDG 90), conducts an underwater rescue approach technique "
            "with 130321-N-ZK021-001.jpg"
        ),
        "aliases": ("130321-N-ZK021-001",),
        "source_group": "WMC_DOD_130321-N-ZK021_underwater_rescue",
        "priority_context": "underwater rescue approach with source-described simulated victim",
    },
    {
        "source_id": "WMC_130321-N-ZK021-002",
        "title": (
            "File:U.S. Navy Logistics Specialist 3rd Class Peter Davidson, right, "
            "a search and rescue swimmer assigned to the guided missile destroyer "
            "USS Chafee (DDG 90), conducts an underwater rescue approach technique "
            "with 130321-N-ZK021-002.jpg"
        ),
        "aliases": ("130321-N-ZK021-002", "894193"),
        "source_group": "WMC_DOD_130321-N-ZK021_underwater_rescue",
        "priority_context": "underwater rescue approach with source-described simulated victim",
    },
    {
        "source_id": "WMC_121112-M-JR941-004",
        "title": "File:121112-M-JR941-004 (8200245822).jpg",
        "aliases": ("121112-M-JR941-004", "8200245822"),
        "official_mirror_original_url": (
            "https://live.staticflickr.com/8481/8200245822_c203d63208_o.jpg"
        ),
        "source_group": "WMC_DOD_121112-M-JR941_water_survival",
        "priority_context": "surface tow of source-described drowning-victim role player",
    },
    {
        "source_id": "WMC_151209-M-ZO893-089",
        "title": (
            "File:Marine Corps Instructor Course of Water Survival conduct open water "
            "rescue exercise 151209-M-ZO893-089.jpg"
        ),
        "aliases": ("151209-M-ZO893-089",),
        "source_group": "WMC_DOD_151209-M-ZO893_open_water_rescue",
        "priority_context": "open-water long-distance drill with potentially small/far subjects",
    },
    {
        "source_id": "WMC_DVIDS_8583010",
        "title": "File:HADR Exercise with Colombian Military (8583010).jpg",
        "aliases": ("8583010", "240810-N-NS135-1294"),
        "source_group": "WMC_DVIDS_8583010_hadr_open_water",
        "priority_context": "crowded open-water boat extraction of source-described simulated victim",
    },
    {
        "source_id": "WMC_160613-Z-GT365-300",
        "title": "File:NC Guardsmen learn swift water rescue techniques 160613-Z-GT365-300.jpg",
        "aliases": ("160613-Z-GT365-300",),
        "source_group": "WMC_DOD_160613-Z-GT365_swift_water",
        "priority_context": "swift-water scene with multiple source-described simulated victims",
    },
    {
        "source_id": "WMC_RNLI_Lifeguards_2",
        "title": "File:RNLI Lifeguards 2.jpg",
        "aliases": ("RNLI Lifeguards 2",),
        "official_mirror_original_url": (
            "https://live.staticflickr.com/7083/7199648850_41e243a1c3_o.jpg"
        ),
        "source_group": "WMC_RNLI_unconscious_person_PWC_demo",
        "priority_context": "source-described unconscious-person recovery from water by PWC",
    },
    {
        "source_id": "WMC_120608-N-BJ279-075",
        "title": (
            "File:Flickr - Official U.S. Navy Imagery - U.S. Navy divers conduct an "
            "unconscious diver drill with Bahamian divers..jpg"
        ),
        "aliases": ("120608-N-BJ279-075", "7186963891"),
        "source_group": "WMC_DOD_120608-N-BJ279_unconscious_diver",
        "priority_context": "source-described underwater unconscious-diver drill",
    },
    {
        "source_id": "WMC_unconscious_scuba_ascent",
        "title": "File:Practising ascent with an unconscious scuba diver.jpg",
        "aliases": ("Practising ascent with an unconscious scuba diver", "5766795983"),
        "official_mirror_original_url": (
            "https://live.staticflickr.com/2596/5766795983_84eb6dfcc7_o.jpg"
        ),
        "source_group": "WMC_Flickr_5766795983_diver_rescue",
        "priority_context": "underwater practice ascent with source-described unconscious diver",
    },
    {
        "source_id": "WMC_80-G-K-2820",
        "title": (
            "File:U.S. Navy Flight Nurses practice how to get an unconscious person "
            "into a life raft, in 1944-1945 (80-G-K-2820).jpg"
        ),
        "aliases": ("80-G-K-2820",),
        "source_group": "WMC_NHHC_80-G-K-2820_life_raft",
        "priority_context": "crowded life-raft training with source-described unconscious person",
    },
    {
        "source_id": "WMC_130319-A-BP373-727",
        "title": "File:Keeler lifeguards pool their weight 130319-A-BP373-727.jpg",
        "aliases": ("130319-A-BP373-727",),
        "source_group": "WMC_DOD_130319-A-BP373_military_lifeguard",
        "priority_context": "pool scene with source-described drowning-victim role player",
    },
    {
        "source_id": "WMC_160829-N-QW941-200",
        "title": "File:Pacific Partnership 2016 160829-N-QW941-200.jpg",
        "aliases": ("160829-N-QW941-200",),
        "source_group": "WMC_DOD_160829-N-QW941_open_water_rescue",
        "priority_context": (
            "crowded open-water exercise with multiple rescuers and source-described "
            "simulated casualties"
        ),
    },
    {
        "source_id": "WMC_160829-N-QW941-196",
        "title": "File:160829-N-QW941-196 (29157547340).jpg",
        "aliases": ("160829-N-QW941-196", "29157547340"),
        "official_mirror_original_url": (
            "https://live.staticflickr.com/8388/29157547340_91e885a755_o.jpg"
        ),
        "source_group": "WMC_DOD_160829-N-QW941_open_water_rescue",
        "priority_context": (
            "open-water rescue-basket exercise with source-described simulated casualty"
        ),
    },
    {
        "source_id": "WMC_DVIDS_9006156",
        "title": "File:12th LLB Executes Open Water Safety Swimmer Training (9006156).jpg",
        "aliases": ("9006156",),
        "source_group": "WMC_DVIDS_9006156_9006157_open_water_safety",
        "priority_context": (
            "wide open-water scene with source-described simulated casualty transfer"
        ),
    },
    {
        "source_id": "WMC_DVIDS_9006157",
        "title": "File:12th LLB Executes Open Water Safety Swimmer Training (9006157).jpg",
        "aliases": ("9006157",),
        "source_group": "WMC_DVIDS_9006156_9006157_open_water_safety",
        "priority_context": (
            "wide open-water scene with source-described simulated casualty transfer"
        ),
    },
    {
        "source_id": "WMC_DVIDS_9824687",
        "title": (
            "File:Pacific Partnership 2026 Participants Conduct a Water Rescue "
            "Exercise in Sibolga, Indonesia (9824687).jpg"
        ),
        "aliases": ("9824687",),
        "source_group": "WMC_DVIDS_9824687_multinational_water_rescue",
        "priority_context": (
            "crowded multi-person open-water recovery exercise with source-described victim"
        ),
    },
    {
        "source_id": "WMC_110603-M-EY704-992",
        "title": "File:VMR-1 certifies for search, rescue 110603-M-EY704-992.jpg",
        "aliases": ("110603-M-EY704-992",),
        "source_group": "WMC_DOD_110603-M-EY704_ocean_recovery",
        "priority_context": "ocean tow toward a rescue sling during source-described rescue drill",
    },
    {
        "source_id": "WMC_110603-M-EY704-200",
        "title": "File:USMC-110603-M-EY704-200.jpg",
        "aliases": ("110603-M-EY704-200",),
        "source_group": "WMC_DOD_110603-M-EY704_ocean_recovery",
        "priority_context": "open-ocean search-and-rescue drill with a distant recovery subject",
    },
    {
        "source_id": "WMC_110603-M-EY704-227",
        "title": "File:USMC-110603-M-EY704-227.jpg",
        "aliases": ("110603-M-EY704-227",),
        "source_group": "WMC_DOD_110603-M-EY704_ocean_recovery",
        "priority_context": "open-ocean search-and-rescue drill with a distant recovery subject",
    },
    {
        "source_id": "WMC_USN_sailor_toward_simulated_casualty",
        "title": (
            "File:Flickr - Official U.S. Navy Imagery - A Sailor swims toward a "
            "simulated casualty..jpg"
        ),
        "aliases": (
            "Flickr - Official U.S. Navy Imagery - A Sailor swims toward a simulated casualty",
        ),
        "source_group": "WMC_DOD_sailor_toward_simulated_casualty",
        "priority_context": (
            "wide water scene with a source-described simulated casualty at distance"
        ),
    },
    {
        "source_id": "WMC_110811-N-WV964-019",
        "title": (
            "File:US Navy 110811-N-WV964-019 Search and rescue swimmer Lt. j.g. "
            "Daniel Royal swims towards a body during a man overboard recovery drill.jpg"
        ),
        "aliases": ("110811-N-WV964-019",),
        "source_group": "WMC_DOD_110811-N-WV964_man_overboard",
        "priority_context": (
            "extreme wide-shot man-overboard drill; source calls the distant target a body"
        ),
    },
    {
        "source_id": "WMC_160531-N-ZZ999-001",
        "title": "File:160531-N-ZZ999-001 (26803393343).jpg",
        "aliases": ("160531-N-ZZ999-001", "26803393343"),
        "official_mirror_original_url": (
            "https://live.staticflickr.com/7339/26803393343_db8cd6b3c0_o.jpg"
        ),
        "source_group": "WMC_DOD_160531-N-ZZ999_man_overboard",
        "priority_context": "wide man-overboard recovery exercise with small subjects in water",
    },
    {
        "source_id": "WMC_140624-N-WD757-130",
        "title": "File:USS Arleigh Burke search and rescue swimmer 140624-N-WD757-130.jpg",
        "aliases": ("140624-N-WD757-130",),
        "source_group": "WMC_DOD_140624-N-WD757_shipboard_rescue",
        "priority_context": "shipboard search-and-rescue scene with a small subject in open water",
    },
)

MANIFEST_FIELDS = (
    "source_id",
    "source_type",
    "status",
    "source_group",
    "priority_context",
    "commons_title_requested",
    "commons_title_resolved",
    "source_page_url",
    "source_page_final_url",
    "direct_original_url",
    "direct_original_final_url",
    "official_mirror_original_url",
    "official_mirror_final_url",
    "media_request_url",
    "media_request_final_url",
    "media_request_source",
    "caption_from_source",
    "artist",
    "credit",
    "license_short_name",
    "license_url",
    "usage_terms",
    "rights_verified",
    "repository_sha1",
    "sha1_verified",
    "sha256",
    "expected_bytes",
    "actual_bytes",
    "expected_width",
    "expected_height",
    "actual_width",
    "actual_height",
    "image_format",
    "mime",
    "content_type",
    "page_sha256",
    "metadata_sha256",
    "local_media",
    "local_page_html",
    "local_api_metadata",
    "existing_source_manifest_hits",
    "existing_sha256_manifest_hits",
    "source_caption_is_not_project_label",
    "automatic_labeling",
    "label_status",
    "manual_review_required",
    "eligible_for_training",
    "error",
)

PREDOWNLOAD_FIELDS = (
    "source_id",
    "status",
    "source_page_url",
    "license_short_name",
    "license_url",
    "direct_original_url",
    "official_mirror_original_url",
    "media_request_url",
    "media_request_source",
    "repository_sha1",
    "expected_bytes",
    "expected_width",
    "expected_height",
    "caption_from_source",
    "existing_source_manifest_hits",
    "error",
)


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def digest(payload: bytes, algorithm: str = "sha256") -> str:
    return hashlib.new(algorithm, payload).hexdigest().lower()


def clean_html(value: str) -> str:
    return re.sub(
        r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value or ""))
    ).strip()


def page_url(title: str) -> str:
    return "https://commons.wikimedia.org/wiki/" + quote(
        title.replace(" ", "_"), safe="():,.-_"
    )


def is_forbidden_path(path: Path) -> bool:
    parts = [part.lower() for part in path.relative_to(ROOT).parts]
    return any(
        "locked" in part
        or "external" in part
        or part == "test"
        or part == "tests"
        or part.startswith("test_")
        or part.endswith("_test")
        for part in parts
    )


def scan_allowed_manifests(
    identifiers: list[str],
) -> tuple[dict[str, list[str]], dict[str, str], list[str]]:
    hits = {identifier: [] for identifier in identifiers}
    contents: dict[str, str] = {}
    excluded: list[str] = []
    this_manifest = (REPORT / "source_manifest.csv").resolve()

    for path in sorted(ROOT.rglob("source_manifest.csv")):
        if path.resolve() == this_manifest:
            continue
        if is_forbidden_path(path):
            excluded.append(relative(path))
            continue
        rel = relative(path)
        try:
            content = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        contents[rel] = content.lower()
        for identifier in identifiers:
            if identifier.lower() in contents[rel]:
                hits[identifier].append(rel)
    return hits, contents, excluded


def fetch_response(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, str] | None = None,
    attempts: int = 5,
    defer_on_rate_limit: bool = False,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = session.get(
                url, params=params, timeout=(15, 90), allow_redirects=True
            )
            if response.status_code == 429 and defer_on_rate_limit:
                retry_after = response.headers.get("retry-after", "")
                raise OriginalMediaRateLimited(
                    "source returned HTTP 429"
                    + (f"; Retry-After={retry_after}" if retry_after else "")
                )
            if response.status_code == 429 or 500 <= response.status_code < 600:
                retry_after = response.headers.get("retry-after", "")
                delay = float(retry_after) if retry_after.isdigit() else min(2**attempt, 10)
                if attempt + 1 < attempts:
                    time.sleep(delay)
                    continue
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 10))
    raise RuntimeError(f"failed to fetch after {attempts} attempts: {url}") from last_error


def license_is_allowed(short_name: str, license_url: str) -> bool:
    text = f"{short_name} {license_url}".lower()
    if any(token in text for token in ("noncommercial", "by-nc", "no derivatives", "by-nd")):
        return False
    if "public domain" in text or "publicdomain" in text or "cc0" in text:
        return True
    return bool(
        re.search(r"\bcc\s*by(?:-sa)?\s*(?:1\.0|2\.0|2\.5|3\.0|4\.0)\b", text)
        or re.search(r"creativecommons\.org/licenses/by(?:-sa)?/(?:1\.0|2\.0|2\.5|3\.0|4\.0)", text)
    )


def empty_row(target: dict[str, object], existing_hits: list[str]) -> dict[str, object]:
    row: dict[str, object] = {field: "" for field in MANIFEST_FIELDS}
    row.update(
        {
            "source_id": target["source_id"],
            "source_type": "Wikimedia_Commons_original_still",
            "status": "pending_metadata",
            "source_group": target["source_group"],
            "priority_context": target["priority_context"],
            "commons_title_requested": target["title"],
            "source_page_url": page_url(str(target["title"])),
            "existing_source_manifest_hits": json.dumps(existing_hits, ensure_ascii=False),
            "existing_sha256_manifest_hits": "[]",
            "source_caption_is_not_project_label": True,
            "automatic_labeling": False,
            "label_status": "unlabeled_source_caption_candidate",
            "manual_review_required": True,
            "eligible_for_training": False,
        }
    )
    return row


def prepare_metadata(
    session: requests.Session,
    target: dict[str, object],
    existing_hits: list[str],
) -> tuple[dict[str, object], dict[str, object] | None]:
    row = empty_row(target, existing_hits)
    if existing_hits:
        row.update(
            status="skipped_existing_source_manifest",
            error="candidate identifier already occurs in an allowed source_manifest.csv",
        )
        return row, None

    source_id = str(target["source_id"])
    try:
        page_path = PAGES / f"{source_id}.html"
        metadata_path = METADATA / f"{source_id}.json"
        if page_path.is_file() and metadata_path.is_file():
            page_bytes = page_path.read_bytes()
            api_payload = metadata_path.read_bytes()
            if b"<html" not in page_bytes[:4096].lower():
                raise ValueError("cached Commons source page is not recognizable HTML")
            api_data = json.loads(api_payload)
            source_page_final_url = str(row["source_page_url"])
        else:
            source_response = fetch_response(session, str(row["source_page_url"]))
            page_bytes = source_response.content
            if "text/html" not in source_response.headers.get("content-type", ""):
                raise ValueError("Commons source page did not return HTML")
            page_path.write_bytes(page_bytes)

            api_params = {
                "action": "query",
                "format": "json",
                "prop": "imageinfo",
                "iiprop": "url|size|sha1|mime|extmetadata",
                "titles": str(target["title"]),
                "redirects": "1",
                "maxlag": "5",
            }
            api_response = fetch_response(session, API_URL, params=api_params)
            api_payload = api_response.content
            api_data = api_response.json()
            metadata_path.write_bytes(api_payload)
            source_page_final_url = source_response.url

        pages = list(api_data.get("query", {}).get("pages", {}).values())
        if len(pages) != 1 or "missing" in pages[0] or not pages[0].get("imageinfo"):
            raise ValueError("Commons API did not resolve exactly one file page")
        resolved = pages[0]
        info = resolved["imageinfo"][0]
        ext = info.get("extmetadata", {})

        def ext_value(key: str) -> str:
            return clean_html(str(ext.get(key, {}).get("value", "")))

        original_url = str(info.get("url", ""))
        parsed = urlsplit(original_url)
        if parsed.scheme != "https" or parsed.hostname != "upload.wikimedia.org":
            raise ValueError(f"unexpected Commons original-media URL: {original_url}")
        official_mirror_url = str(target.get("official_mirror_original_url", ""))
        media_request_url = original_url
        media_request_source = "Wikimedia_Commons_repository_original"
        if official_mirror_url:
            mirror_parts = urlsplit(official_mirror_url)
            if (
                mirror_parts.scheme != "https"
                or mirror_parts.hostname != "live.staticflickr.com"
                or not mirror_parts.path.lower().endswith("_o.jpg")
            ):
                raise ValueError(
                    f"unexpected official Flickr original mirror URL: {official_mirror_url}"
                )
            media_request_url = official_mirror_url
            media_request_source = "official_Flickr_CDN_original_mirror"
        license_short = ext_value("LicenseShortName")
        license_url = ext_value("LicenseUrl")
        if not license_is_allowed(license_short, license_url):
            raise ValueError(
                f"license is missing or outside the allowlist: {license_short!r}, {license_url!r}"
            )
        source_caption = ext_value("ImageDescription")
        if not source_caption:
            raise ValueError("Commons metadata has no source-provided image description")
        repository_sha1 = str(info.get("sha1", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{40}", repository_sha1):
            raise ValueError("Commons API did not provide a valid repository SHA-1")
        width = int(info.get("width", 0))
        height = int(info.get("height", 0))
        expected_bytes = int(info.get("size", 0))
        mime = str(info.get("mime", ""))
        if not mime.startswith("image/") or min(width, height) < 300 or expected_bytes < 20_000:
            raise ValueError(
                f"implausible original metadata: {mime}, {width}x{height}, {expected_bytes} bytes"
            )

        row.update(
            status="metadata_verified_pending_download",
            commons_title_resolved=resolved.get("title", ""),
            source_page_final_url=source_page_final_url,
            direct_original_url=original_url,
            official_mirror_original_url=official_mirror_url,
            media_request_url=media_request_url,
            media_request_source=media_request_source,
            caption_from_source=source_caption,
            artist=ext_value("Artist"),
            credit=ext_value("Credit"),
            license_short_name=license_short,
            license_url=license_url,
            usage_terms=ext_value("UsageTerms"),
            rights_verified=True,
            repository_sha1=repository_sha1,
            expected_bytes=expected_bytes,
            expected_width=width,
            expected_height=height,
            mime=mime,
            page_sha256=digest(page_bytes),
            metadata_sha256=digest(api_payload),
            local_page_html=relative(page_path),
            local_api_metadata=relative(metadata_path),
        )
        return row, info
    except Exception as error:
        row.update(status="failed_metadata", error=f"{type(error).__name__}: {error}")
        return row, None


def image_properties(payload: bytes) -> tuple[int, int, str]:
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        image_format = image.format or ""
        image.verify()
    return width, height, image_format


def download_original(
    session: requests.Session,
    row: dict[str, object],
    manifest_contents: dict[str, str],
) -> None:
    if row["status"] != "metadata_verified_pending_download":
        return
    try:
        response = fetch_response(
            session,
            str(row["media_request_url"]),
            defer_on_rate_limit=True,
        )
        payload = response.content
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip()
        if not content_type.startswith("image/"):
            raise ValueError(f"unexpected original-media content type: {content_type}")
        actual_sha1 = digest(payload, "sha1")
        if actual_sha1 != row["repository_sha1"]:
            raise ValueError(
                f"repository SHA-1 mismatch: expected {row['repository_sha1']}, got {actual_sha1}"
            )
        if len(payload) != int(row["expected_bytes"]):
            raise ValueError(
                f"byte-count mismatch: expected {row['expected_bytes']}, got {len(payload)}"
            )
        width, height, image_format = image_properties(payload)
        if (width, height) != (int(row["expected_width"]), int(row["expected_height"])):
            raise ValueError(
                "dimension mismatch: expected "
                f"{row['expected_width']}x{row['expected_height']}, got {width}x{height}"
            )

        suffix = ".jpg" if image_format.upper() == "JPEG" else f".{image_format.lower()}"
        media_path = MEDIA / f"{row['source_id']}{suffix}"
        media_path.write_bytes(payload)
        sha256 = digest(payload)
        hash_hits = [
            manifest for manifest, content in manifest_contents.items() if sha256 in content
        ]
        row.update(
            status=(
                "downloaded_duplicate_quarantined"
                if hash_hits
                else "downloaded_unlabeled_review_candidate"
            ),
            direct_original_final_url=(
                response.url
                if row["media_request_source"] == "Wikimedia_Commons_repository_original"
                else ""
            ),
            official_mirror_final_url=(
                response.url
                if row["media_request_source"] == "official_Flickr_CDN_original_mirror"
                else ""
            ),
            media_request_final_url=response.url,
            sha1_verified=True,
            sha256=sha256,
            actual_bytes=len(payload),
            actual_width=width,
            actual_height=height,
            image_format=image_format,
            content_type=content_type,
            local_media=relative(media_path),
            existing_sha256_manifest_hits=json.dumps(hash_hits, ensure_ascii=False),
        )
    except OriginalMediaRateLimited as error:
        row.update(
            status="deferred_source_rate_limited",
            error=f"{type(error).__name__}: {error}",
        )
    except Exception as error:
        row.update(status="failed_download", error=f"{type(error).__name__}: {error}")


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_predownload(rows: list[dict[str, object]]) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT / "predownload_provenance.csv", PREDOWNLOAD_FIELDS, rows)
    with (REPORT / "predownload_provenance.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = {field: row.get(field, "") for field in PREDOWNLOAD_FIELDS}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_final(
    rows: list[dict[str, object]],
    manifest_contents: dict[str, str],
    excluded_manifests: list[str],
) -> None:
    write_csv(REPORT / "source_manifest.csv", MANIFEST_FIELDS, rows)
    failures = [
        row
        for row in rows
        if row["status"]
        not in (
            "downloaded_unlabeled_review_candidate",
            "downloaded_duplicate_quarantined",
        )
    ]
    write_csv(
        REPORT / "failures.csv",
        (
            "source_id",
            "status",
            "source_page_url",
            "license_short_name",
            "direct_original_url",
            "error",
        ),
        failures,
    )
    with (STAGING / "download_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    downloaded = [
        row for row in rows if row["status"] == "downloaded_unlabeled_review_candidate"
    ]
    duplicates = [row for row in rows if row["status"] == "downloaded_duplicate_quarantined"]
    summary = {
        "status": "completed_with_failures" if failures else "completed",
        "round": 3,
        "target_count": len(rows),
        "downloaded_novel_unlabeled_candidates": len(downloaded),
        "downloaded_duplicate_quarantined": len(duplicates),
        "failed_or_skipped": len(failures),
        "original_media_total_bytes": sum(int(row["actual_bytes"]) for row in downloaded),
        "predownload_provenance_written_before_media_requests": True,
        "source_manifest_files_scanned": len(manifest_contents),
        "source_manifests_scanned": sorted(manifest_contents),
        "test_external_or_locked_manifests_excluded_without_reading": excluded_manifests,
        "source_caption_is_not_project_label": True,
        "automatic_labeling": False,
        "manual_review_required": True,
        "eligible_for_training": False,
        "training_run": False,
        "fixed_test_external_or_locked_data_accessed": False,
        "existing_dataset_modified": False,
        "staging_directory": relative(STAGING),
        "report_directory": relative(REPORT),
        "note": (
            "Rights, original-file integrity, and source captions are recorded. "
            "No source caption has been converted into a project class label; content, "
            "identity leakage, grouping, and task suitability require manual review."
        ),
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    for directory in (PAGES, METADATA, MEDIA, REPORT):
        directory.mkdir(parents=True, exist_ok=True)

    aliases_by_source: dict[str, list[str]] = {}
    identifiers: list[str] = []
    for target in COMMONS_TARGETS:
        values = [str(target["source_id"]), str(target["title"]), *target["aliases"]]
        aliases_by_source[str(target["source_id"])] = [str(value) for value in values]
        identifiers.extend(str(value) for value in values)
    hits, manifest_contents, excluded_manifests = scan_allowed_manifests(identifiers)

    session = requests.Session()
    # Commons is more reliable here without inheriting stale desktop proxy
    # variables; requests still performs ordinary TLS certificate validation.
    session.trust_env = False
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8"})

    rows: list[dict[str, object]] = []
    for target in COMMONS_TARGETS:
        source_hits = sorted(
            {
                manifest
                for alias in aliases_by_source[str(target["source_id"])]
                for manifest in hits[alias]
            }
        )
        row, _ = prepare_metadata(session, target, source_hits)
        rows.append(row)
        time.sleep(0.8)

    # The persistent pre-download table is completed before the first original
    # media URL is requested.
    write_predownload(rows)

    download_order = sorted(
        rows,
        key=lambda row: (
            row.get("media_request_source") != "official_Flickr_CDN_original_mirror",
            str(row.get("source_id", "")),
        ),
    )
    commons_original_rate_limited = False
    for row in download_order:
        if (
            commons_original_rate_limited
            and row.get("media_request_source")
            == "Wikimedia_Commons_repository_original"
            and row.get("status") == "metadata_verified_pending_download"
        ):
            row.update(
                status="deferred_source_rate_limited_without_request",
                error=(
                    "A preceding Commons original request returned HTTP 429; this item "
                    "was not requested, to avoid extending the shared-source rate limit."
                ),
            )
            continue
        download_original(session, row, manifest_contents)
        if row.get("status") == "deferred_source_rate_limited":
            commons_original_rate_limited = True
        # Keep original-media traffic deliberately low; the shared anonymous
        # Wikimedia egress is rate-limited more aggressively than page/API traffic.
        time.sleep(2.5)

    write_final(rows, manifest_contents, excluded_manifests)
    return 1 if any(str(row["status"]).startswith("failed_") for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
