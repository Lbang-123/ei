"""Validate the quarantined video-candidate registry and downloaded files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_COLUMNS = {
    "candidate_id",
    "source_name",
    "url",
    "media_type",
    "proposed_role",
    "reported_duration_s",
    "license_status",
    "license_evidence_url",
    "download_status",
    "manual_content_review",
    "independence_status",
    "event_annotation_status",
    "notes",
}
MANIFEST_COLUMNS = {
    "candidate_id",
    "relative_path",
    "sha256",
    "size_bytes",
    "duration_s",
    "width",
    "height",
    "fps",
    "frame_count",
    "codec",
    "probe_status",
}
SEGMENT_COLUMNS = {
    "candidate_id",
    "video_path",
    "segment_id",
    "onset_s",
    "offset_s",
    "observed_content",
    "provisional_role",
    "score_eligibility",
    "review_method",
    "boundary_uncertainty_s",
    "review_status",
    "reviewer_type",
    "notes",
}
DOWNLOADED_STATES = {"downloaded_original_stream", "downloaded_review_proxy"}
LOCAL_MEDIA_STATES = DOWNLOADED_STATES | {"quarantined_do_not_use"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "data" / "video_source_candidates.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "video_candidates" / "media_manifest.csv",
    )
    parser.add_argument(
        "--segments",
        type=Path,
        default=ROOT / "data" / "video_candidate_segment_review.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "video_candidates" / "validation.json",
    )
    return parser.parse_args()


def read_csv(path: Path, required: set[str]) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return [], [f"missing_csv:{path}"]
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = sorted(required - fields)
        if missing:
            errors.append(f"missing_columns:{path}:{','.join(missing)}")
        rows = list(reader)
    return rows, errors


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def duplicate_ids(rows: list[dict[str, str]]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        candidate_id = row.get("candidate_id", "").strip()
        if candidate_id in seen:
            duplicates.add(candidate_id)
        seen.add(candidate_id)
    return sorted(duplicates)


def duplicate_values(rows: list[dict[str, str]], key: str) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        value = row.get(key, "").strip()
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)


def resolve_workspace_path(relative_path: str) -> Path:
    path = (ROOT / relative_path).resolve()
    path.relative_to(ROOT.resolve())
    return path


def validate() -> tuple[dict[str, object], int]:
    args = parse_args()
    candidates, errors = read_csv(args.candidates, CANDIDATE_COLUMNS)
    manifest, manifest_errors = read_csv(args.manifest, MANIFEST_COLUMNS)
    errors.extend(manifest_errors)
    segments, segment_errors = read_csv(args.segments, SEGMENT_COLUMNS)
    errors.extend(segment_errors)
    warnings: list[str] = []

    candidate_duplicates = duplicate_ids(candidates)
    manifest_duplicates = duplicate_ids(manifest)
    errors.extend(f"duplicate_candidate_id:{value}" for value in candidate_duplicates)
    errors.extend(f"duplicate_manifest_id:{value}" for value in manifest_duplicates)
    errors.extend(
        f"duplicate_segment_id:{value}"
        for value in duplicate_values(segments, "segment_id")
    )

    candidate_by_id = {
        row.get("candidate_id", "").strip(): row
        for row in candidates
        if row.get("candidate_id", "").strip()
    }
    manifest_by_id = {
        row.get("candidate_id", "").strip(): row
        for row in manifest
        if row.get("candidate_id", "").strip()
    }

    for candidate_id, row in candidate_by_id.items():
        if not row.get("url", "").strip():
            errors.append(f"missing_source_url:{candidate_id}")
        if not row.get("license_evidence_url", "").strip():
            warnings.append(f"missing_license_evidence_url:{candidate_id}")
        if row.get("download_status", "").strip() in LOCAL_MEDIA_STATES:
            if candidate_id not in manifest_by_id:
                errors.append(f"local_media_without_manifest:{candidate_id}")

    verified_files = 0
    for candidate_id, row in manifest_by_id.items():
        if candidate_id not in candidate_by_id:
            errors.append(f"manifest_without_candidate:{candidate_id}")
        relative_path = row.get("relative_path", "").strip()
        try:
            path = resolve_workspace_path(relative_path)
        except (ValueError, OSError):
            errors.append(f"path_outside_workspace:{candidate_id}:{relative_path}")
            continue
        if not path.is_file():
            errors.append(f"missing_media_file:{candidate_id}:{relative_path}")
            continue
        try:
            expected_size = int(row.get("size_bytes", ""))
        except ValueError:
            errors.append(f"invalid_size_bytes:{candidate_id}")
            continue
        if path.stat().st_size != expected_size:
            errors.append(
                f"size_mismatch:{candidate_id}:{path.stat().st_size}:{expected_size}"
            )
            continue
        expected_hash = row.get("sha256", "").strip().upper()
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            errors.append(f"sha256_mismatch:{candidate_id}:{actual_hash}:{expected_hash}")
            continue
        verified_files += 1

    segment_groups: dict[str, list[dict[str, str]]] = {}
    eligible_seconds = 0.0
    for row in segments:
        candidate_id = row.get("candidate_id", "").strip()
        segment_groups.setdefault(candidate_id, []).append(row)
        if candidate_id not in manifest_by_id:
            errors.append(f"segment_without_manifest:{candidate_id}")
        if row.get("video_path", "").strip() != manifest_by_id.get(
            candidate_id, {}
        ).get("relative_path", "").strip():
            errors.append(f"segment_path_mismatch:{row.get('segment_id', '').strip()}")
        try:
            onset = float(row.get("onset_s", ""))
            offset = float(row.get("offset_s", ""))
            uncertainty = float(row.get("boundary_uncertainty_s", ""))
        except ValueError:
            errors.append(f"invalid_segment_number:{row.get('segment_id', '').strip()}")
            continue
        if onset < 0 or offset <= onset:
            errors.append(f"invalid_segment_bounds:{row.get('segment_id', '').strip()}")
        if uncertainty < 0:
            errors.append(
                f"negative_boundary_uncertainty:{row.get('segment_id', '').strip()}"
            )
        if row.get("score_eligibility", "").strip().startswith("eligible"):
            eligible_seconds += max(0.0, offset - onset)

    for candidate_id, rows in segment_groups.items():
        try:
            ordered = sorted(rows, key=lambda row: float(row["onset_s"]))
            manifest_duration = float(manifest_by_id[candidate_id]["duration_s"])
        except (KeyError, ValueError):
            continue
        if abs(float(ordered[0]["onset_s"])) > 1e-6:
            errors.append(f"segment_coverage_not_zero:{candidate_id}")
        for left, right in zip(ordered, ordered[1:]):
            gap = float(right["onset_s"]) - float(left["offset_s"])
            if abs(gap) > 1e-6:
                errors.append(f"segment_gap_or_overlap:{candidate_id}:{gap:.6f}")
        final_offset = float(ordered[-1]["offset_s"])
        if abs(final_offset - manifest_duration) > 1e-5:
            errors.append(
                f"segment_duration_mismatch:{candidate_id}:"
                f"{final_offset:.6f}:{manifest_duration:.6f}"
            )

    report: dict[str, object] = {
        "status": "fail" if errors else "pass",
        "candidate_rows": len(candidates),
        "manifest_rows": len(manifest),
        "segment_rows": len(segments),
        "segmented_videos": len(segment_groups),
        "provisionally_eligible_negative_seconds": round(eligible_seconds, 6),
        "local_media_registry_rows": sum(
            row.get("download_status", "").strip() in LOCAL_MEDIA_STATES
            for row in candidates
        ),
        "usable_downloaded_registry_rows": sum(
            row.get("download_status", "").strip() in DOWNLOADED_STATES
            for row in candidates
        ),
        "quarantined_registry_rows": sum(
            row.get("download_status", "").strip() == "quarantined_do_not_use"
            for row in candidates
        ),
        "verified_files": verified_files,
        "errors": sorted(errors),
        "warnings": sorted(warnings),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report, int(bool(errors))


if __name__ == "__main__":
    _, exit_code = validate()
    raise SystemExit(exit_code)
