#!/usr/bin/env python3
"""Download the University dataset originals exposed by Roboflow's public search.

Unauthenticated Roboflow Universe browsing intentionally returns at most 50
records for this project.  This script respects that limit and records the
reported total so the partial download cannot be mistaken for the full set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


SEARCH_URL = "https://app.roboflow.com/datasets/roboql/publicDataset"
PROJECT_ID = "BQC3vX8CP43RcHc16jvH"
WORKSPACE_ID = "Jz3sZ0k9wRX1FbRVC1kQBMMsyEt2"
ANNOTATION_GROUP = "Swimming-and-Drowning-Detection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def safe_name(name: str) -> str:
    return "".join(character if character not in '<>:"/\\|?*' else "_" for character in name)


def fetch_public_records() -> tuple[list[dict], int]:
    body = {
        "annotationGroup": ANNOTATION_GROUP,
        "pageSize": 50,
        "projectId": PROJECT_ID,
        "query": "",
        "sortImage": "",
        "startingIndex": 0,
        "workspaceId": WORKSPACE_ID,
        "knn": False,
    }
    response = requests.post(
        SEARCH_URL,
        json=body,
        headers={"User-Agent": "drowning-dataset-audit/1.0"},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("success"):
        raise RuntimeError(f"Roboflow search failed: {data}")
    return data.get("similarImages", []), int(data.get("info", {}).get("total", 0))


def download_record(record: dict, image_dir: Path) -> dict:
    source_id = record["id"]
    owner = record["owner"]
    url = f"https://source.roboflow.com/{owner}/{source_id}/original.jpg"
    response = None
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "drowning-dataset-audit/1.0"},
                timeout=90,
            )
            response.raise_for_status()
            break
        except requests.RequestException as error:
            last_error = error
            time.sleep(min(2 ** attempt, 20))
    if response is None or not response.ok:
        raise RuntimeError(f"Failed after retries: {url}") from last_error
    content_type = response.headers.get("content-type", "image/jpeg").split(";", 1)[0]
    extension = mimetypes.guess_extension(content_type) or ".jpg"
    filename = f"{source_id}__{safe_name(record['name'])}"
    if not Path(filename).suffix:
        filename += extension
    destination = image_dir / filename
    destination.write_bytes(response.content)
    return {
        "source_id": source_id,
        "owner": owner,
        "original_name": record["name"],
        "downloaded_file": str(destination.resolve()),
        "source_url": url,
        "split": record.get("split", ""),
        "classes": ";".join(
            record.get("annotations", {}).get(ANNOTATION_GROUP, {}).get("classes", [])
        ),
        "annotation_count": record.get("annotations", {})
        .get(ANNOTATION_GROUP, {})
        .get("count", 0),
        "bytes": len(response.content),
        "sha256": hashlib.sha256(response.content).hexdigest(),
        "content_type": content_type,
    }


def main() -> None:
    args = parse_args()
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records, reported_total = fetch_public_records()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_record, record, image_dir): record for record in records}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: row["source_id"])

    with (args.output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "project_id": PROJECT_ID,
        "workspace_id": WORKSPACE_ID,
        "license": "CC BY 4.0",
        "reported_total_images": reported_total,
        "public_records_returned": len(records),
        "originals_downloaded": len(results),
        "complete": len(results) == reported_total,
        "limitation": (
            "Roboflow public browsing returns only the first 50 records; official sign-in/export "
            "is required for the complete dataset."
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
