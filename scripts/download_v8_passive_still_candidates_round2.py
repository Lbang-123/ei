#!/usr/bin/env python3
"""Stage a second isolated set of DVIDS still candidates for manual review.

Every target in this round must first be present as a same-gallery link in one
of the official DVIDS pages preserved by round 1.  The downloader then saves
the target page and official 2000w_q95 derivative, verifies the explicit
PUBLIC DOMAIN page marking, and records provenance and integrity metadata.

This script never creates labels, never changes a dataset split, and never
starts training.  Paths containing test, external, or locked data are excluded
before any source_manifest.csv is opened.
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import download_v8_passive_still_candidates as base


ROOT = base.ROOT
ROUND1_STAGING = ROOT / "datasets" / "_staging" / "v8_passive_still_candidates"
STAGING = ROOT / "datasets" / "_staging" / "v8_passive_still_candidates_round2"
REPORT = (
    ROOT
    / "reports"
    / "data_expansion_v8_review"
    / "public_still_candidates_round2"
)
PAGES = STAGING / "pages"
IMAGES = STAGING / "images"

# Reuse the thoroughly checked DVIDS page/image parser while redirecting every
# write to the round-2-only directories.
base.STAGING = STAGING
base.REPORT = REPORT
base.PAGES = PAGES
base.IMAGES = IMAGES

TARGET_GROUPS = (
    {
        "seed_page": "DVIDS_1062508.html",
        "slug": "search-and-rescue-swimmer-petty-officer-training-course",
        "ids": ("1062510", "1062511"),
    },
    {
        "seed_page": "DVIDS_2821678.html",
        "slug": "emt-rodeo-2016",
        "ids": (
            "2821649",
            "2821652",
            "2821654",
            "2821656",
            "2821658",
            "2821659",
            "2821661",
            "2821664",
            "2821667",
            "2821669",
            "2821672",
            "2821674",
            "2821677",
            "2821684",
            "2821687",
        ),
    },
    {
        "seed_page": "DVIDS_3095234.html",
        "slug": "sar-limited-training-team",
        "ids": ("3095231", "3095237"),
    },
    {
        "seed_page": "DVIDS_4039567.html",
        "slug": "advanced-swim-qualification",
        "ids": (
            "4039564",
            "4039569",
            "4039572",
            "4039575",
            "4039577",
            "4039579",
        ),
    },
)

ROUND2_FIELDS = base.MANIFEST_FIELDS + (
    "gallery_seed_page",
    "gallery_link_verified",
)


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def is_forbidden_path(path: Path) -> bool:
    """Return True without opening a path from a protected data area."""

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


def find_existing_source_manifest_hits(
    identifiers: list[str],
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Search allowed manifests while excluding protected paths before reads."""

    hits = {identifier: [] for identifier in identifiers}
    scanned: list[str] = []
    excluded: list[str] = []
    this_manifest = (REPORT / "source_manifest.csv").resolve()

    for path in sorted(ROOT.rglob("source_manifest.csv")):
        if path.resolve() == this_manifest:
            continue
        if is_forbidden_path(path):
            excluded.append(relative(path))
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
    return hits, scanned, excluded


def build_targets() -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    for group in TARGET_GROUPS:
        seed_path = ROUND1_STAGING / "pages" / str(group["seed_page"])
        if is_forbidden_path(seed_path):
            raise RuntimeError(f"round-1 seed page resolves to a forbidden path: {seed_path}")
        for source_id in group["ids"]:
            targets.append(
                {
                    "source_id": str(source_id),
                    "page_url": (
                        f"https://www.dvidshub.net/image/{source_id}/{group['slug']}"
                    ),
                    "gallery_seed_path": str(seed_path),
                }
            )
    return targets


def verify_saved_gallery_link(target: dict[str, str]) -> tuple[bool, str]:
    """Verify the target was discovered in its preserved round-1 gallery page."""

    seed_path = Path(target["gallery_seed_path"])
    if is_forbidden_path(seed_path):
        return False, "seed page is inside a forbidden test/external/locked path"
    try:
        page = seed_path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return False, f"could not read saved round-1 seed page: {error}"

    pattern = rf"/image/{re.escape(target['source_id'])}(?:/|[\"'?#])"
    if not re.search(pattern, page, flags=re.IGNORECASE):
        return False, "target is absent from its saved round-1 same-gallery page"
    return True, ""


def failed_gallery_row(
    target: dict[str, str], existing_hits: list[str], error: str
) -> dict[str, object]:
    row = base.empty_row(
        target["source_id"], "DVIDS_still", target["page_url"], existing_hits
    )
    row.update(
        status="failed",
        error=f"GalleryVerificationError: {error}",
        gallery_seed_page=relative(Path(target["gallery_seed_path"])),
        gallery_link_verified=False,
    )
    return row


def download_target(
    session: base.requests.Session,
    target: dict[str, str],
    existing_hits: list[str],
) -> dict[str, object]:
    verified, error = verify_saved_gallery_link(target)
    if not verified:
        return failed_gallery_row(target, existing_hits, error)

    row = base.download_dvids(session, target, existing_hits)
    row.update(
        gallery_seed_page=relative(Path(target["gallery_seed_path"])),
        gallery_link_verified=True,
        automatic_labeling=False,
        label_status="unlabeled_review_candidate",
        manual_review_required=True,
        eligible_for_training=False,
    )
    return row


def write_outputs(
    rows: list[dict[str, object]],
    scanned_manifests: list[str],
    excluded_manifests: list[str],
) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)

    with (REPORT / "source_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=ROUND2_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    failures = [
        row for row in rows if row["status"] != "downloaded_unlabeled_review_candidate"
    ]
    with (REPORT / "failures.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fields = (
            "source_id",
            "source_type",
            "status",
            "page_url",
            "gallery_seed_page",
            "gallery_link_verified",
            "error",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in failures:
            writer.writerow({field: row[field] for field in fields})

    with (STAGING / "download_manifest.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    downloaded = [
        row for row in rows if row["status"] == "downloaded_unlabeled_review_candidate"
    ]
    summary = {
        "status": "completed_with_failures" if failures else "completed",
        "round": 2,
        "target_count": len(rows),
        "saved_gallery_links_verified": sum(
            bool(row["gallery_link_verified"]) for row in rows
        ),
        "downloaded_unlabeled_candidates": len(downloaded),
        "failed_or_skipped": len(failures),
        "dvids_downloaded": len(downloaded),
        "source_manifest_files_scanned": len(scanned_manifests),
        "source_manifests_scanned": scanned_manifests,
        "test_external_or_locked_manifests_excluded_without_reading": excluded_manifests,
        "automatic_labeling": False,
        "manual_review_required": True,
        "eligible_for_training": False,
        "training_run": False,
        "fixed_test_external_or_locked_data_accessed": False,
        "round1_outputs_modified": False,
        "round1_staging_directory": relative(ROUND1_STAGING),
        "staging_directory": relative(STAGING),
        "report_directory": relative(REPORT),
        "note": (
            "All files are provenance-only, unlabeled review candidates. Rights, "
            "content, viewpoint, identity leakage, and label suitability must be "
            "reviewed before any future training eligibility decision."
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

    targets = build_targets()
    identifiers = [target["source_id"] for target in targets]
    existing_hits, scanned_manifests, excluded_manifests = (
        find_existing_source_manifest_hits(identifiers)
    )

    session = base.requests.Session()
    session.headers.update(
        {"User-Agent": base.USER_AGENT, "Accept-Language": "en-US,en;q=0.8"}
    )

    rows: list[dict[str, object]] = []
    for target in targets:
        rows.append(download_target(session, target, existing_hits[target["source_id"]]))
        time.sleep(0.2)

    write_outputs(rows, scanned_manifests, excluded_manifests)
    return 1 if any(row["status"] == "failed" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
