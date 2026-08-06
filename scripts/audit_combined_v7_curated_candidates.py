#!/usr/bin/env python3
"""Cross-audit reviewed v7 video and still candidates before annotation.

This does not merge anything into training.  It checks the reviewed, eligible
candidate subset against v6, the locked confirmatory set, the earlier DVIDS
pool, and each other.  Counts distinguish physical files, visual groups, and
independent production groups.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from build_dvids_v7_candidate_pool import cluster, difference_hash_image, reference_records, signature_image, signature_path
from build_independent_sources_v7_candidate_pool import previous_pool_records


ROOT = Path(__file__).resolve().parents[1]
VIDEO_POOL = ROOT / "datasets" / "_staging" / "independent_sources_v7_candidate_pool_v2"
VIDEO_REPORT = ROOT / "reports" / "data_expansion_v7_review" / "independent_sources_v7_candidate_pool_v2"
VIDEO_POOL_ADDITIONAL = ROOT / "datasets" / "_staging" / "dvids_s3t_passive_round2_candidate_pool"
VIDEO_REPORT_ADDITIONAL = ROOT / "reports" / "data_expansion_v7_review" / "dvids_s3t_passive_round2_candidate_pool"
VIDEO_POOL_ROUND3 = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round3_candidate_pool_v2"
VIDEO_REPORT_ROUND3 = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round3_candidate_pool_v2"
VIDEO_POOL_ROUND4 = ROOT / "datasets" / "_staging" / "dvids_candidate_videos_round4_candidate_pool"
VIDEO_REPORT_ROUND4 = ROOT / "reports" / "data_expansion_v7_review" / "dvids_candidate_videos_round4_candidate_pool"
STILL_REPORT = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7"
STILL_REPORT_ROUND2 = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round2"
STILL_REPORT_ROUND3 = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round3"
STILL_REPORT_ROUND4 = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round4"
STILL_REPORT_ROUND5 = ROOT / "reports" / "data_expansion_v7_review" / "dvids_rescue_galleries_v7_round5"
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "combined_v7_curated_candidate_audit_v5"
ELIGIBLE_CLASSES = {"passive_like_staged_victim_candidate", "water_activity_hard_negative"}


def load_candidates() -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for video_pool, video_report in (
        (VIDEO_POOL, VIDEO_REPORT),
        (VIDEO_POOL_ADDITIONAL, VIDEO_REPORT_ADDITIONAL),
        (VIDEO_POOL_ROUND3, VIDEO_REPORT_ROUND3),
        (VIDEO_POOL_ROUND4, VIDEO_REPORT_ROUND4),
    ):
        with (video_report / "diverse_subset_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["routing_class_name"] not in ELIGIBLE_CLASSES:
                    continue
                candidates.append({
                    "candidate_origin": "reviewed_video_frame",
                    "image": video_pool / row["image"],
                    "routing_class": row["routing_class_name"],
                    "source_id": row["source_stem"],
                    "production_group": row["production_group"],
                    "page_url": row["page_url"],
                    "source_detail": f'{row["source_stem"]}@{row["timestamp_s"]}s',
                    "sha256": row["sha256"].upper(),
                    "dhash": int(row["dhash"], 16),
                    "sharpness": float(row["laplacian_variance"]),
                })
    for still_report in (
        STILL_REPORT,
        STILL_REPORT_ROUND2,
        STILL_REPORT_ROUND3,
        STILL_REPORT_ROUND4,
        STILL_REPORT_ROUND5,
    ):
        with (still_report / "review_decisions.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["review_routing_class"] not in ELIGIBLE_CLASSES or row["train_eligible_after_review"] != "true":
                    continue
                path = ROOT / row["local_curated_image"]
                image = cv2.imread(str(path))
                if image is None:
                    raise OSError(path)
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                with Image.open(path) as opened:
                    dhash = difference_hash_image(opened)
                candidates.append({
                    "candidate_origin": "reviewed_dvids_still",
                    "image": path,
                    "routing_class": row["review_routing_class"],
                    "source_id": f'DVIDS_photo_{row["photo_id"]}',
                    "production_group": row["production_group"],
                    "page_url": row["page_url"],
                    "source_detail": row["title"],
                    "sha256": row["sha256"].upper(),
                    "dhash": dhash,
                    "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                })
    return candidates


def main() -> int:
    if REPORT.exists():
        raise FileExistsError("combined audit already exists; refusing to overwrite")
    REPORT.mkdir(parents=True)
    candidates = load_candidates()

    phashes: list[int] = []
    thumbs: list[np.ndarray] = []
    for candidate in candidates:
        with Image.open(Path(candidate["image"])) as opened:
            phash, thumb = signature_image(opened)
        candidate["phash"] = phash
        phashes.append(phash)
        thumbs.append(thumb)

    conservative_roots, conservative_pairs = cluster(phashes, thumbs, 2, 4.0)
    strict_roots, strict_pairs = cluster(phashes, thumbs, 6, 12.0)
    conservative_ids = {root: index for index, root in enumerate(sorted(set(conservative_roots)))}
    strict_ids = {root: index for index, root in enumerate(sorted(set(strict_roots)))}
    strict_classes: dict[int, set[str]] = {}
    for index, root in enumerate(strict_roots):
        strict_classes.setdefault(root, set()).add(str(candidates[index]["routing_class"]))
    mixed_roots = {root for root, classes in strict_classes.items() if len(classes) > 1}

    # Video rows in this input already passed this reference audit.  Recheck the
    # small still-image subset and also compare it with all eligible video rows.
    references = reference_records() + previous_pool_records()
    video_reference_indices: list[int] = []
    for index, candidate in enumerate(candidates):
        if candidate["candidate_origin"] == "reviewed_video_frame":
            references.append({
                "scope": "reviewed_v7_video_candidate",
                "path": candidate["image"],
                "sha256": candidate["sha256"],
                "dhash": candidate["dhash"],
            })
            video_reference_indices.append(len(references) - 1)

    still_indices = [i for i, candidate in enumerate(candidates) if candidate["candidate_origin"] == "reviewed_dvids_still"]
    exact = {str(reference["sha256"]): reference for reference in references}
    shortlist = {
        ri for ri, reference in enumerate(references)
        if any((int(candidates[i]["dhash"]) ^ int(reference["dhash"])).bit_count() <= 16 for i in still_indices)
    }
    reference_signatures = {ri: signature_path(Path(references[ri]["path"])) for ri in sorted(shortlist)}
    collision_indices: set[int] = set()
    collision_rows: list[dict[str, object]] = []
    for i in still_indices:
        candidate = candidates[i]
        if str(candidate["sha256"]) in exact:
            reference = exact[str(candidate["sha256"])]
            collision_indices.add(i)
            collision_rows.append({
                "candidate_index": i, "candidate_image": Path(candidate["image"]).relative_to(ROOT).as_posix(),
                "collision_type": "exact_sha256", "reference_scope": reference["scope"],
                "reference_image": Path(reference["path"]).relative_to(ROOT).as_posix(),
                "phash_distance": 0, "rgb_mae": "0.0000",
            })
            continue
        best = None
        for ri, (reference_hash, reference_thumb) in reference_signatures.items():
            reference = references[ri]
            if Path(reference["path"]) == Path(candidate["image"]):
                continue
            if (int(candidate["dhash"]) ^ int(reference["dhash"])).bit_count() > 16:
                continue
            distance = (int(candidate["phash"]) ^ reference_hash).bit_count()
            if distance > 6:
                continue
            mae = float(np.abs(thumbs[i].astype(np.int16) - reference_thumb.astype(np.int16)).mean())
            if mae <= 12.0 and (best is None or (distance, mae) < (best[0], best[1])):
                best = (distance, mae, reference)
        if best is not None:
            collision_indices.add(i)
            collision_rows.append({
                "candidate_index": i, "candidate_image": Path(candidate["image"]).relative_to(ROOT).as_posix(),
                "collision_type": "strict_phash_rgb_near_match", "reference_scope": best[2]["scope"],
                "reference_image": Path(best[2]["path"]).relative_to(ROOT).as_posix(),
                "phash_distance": best[0], "rgb_mae": f"{best[1]:.4f}",
            })

    members: dict[int, list[int]] = {}
    for index, root in enumerate(conservative_roots):
        members.setdefault(root, []).append(index)
    selected: set[int] = set()
    for group in members.values():
        eligible = [i for i in group if strict_roots[i] not in mixed_roots and i not in collision_indices]
        if eligible:
            selected.add(max(eligible, key=lambda i: float(candidates[i]["sharpness"])))

    manifest_rows: list[dict[str, object]] = []
    for index, candidate in enumerate(candidates):
        reasons: list[str] = []
        if strict_roots[index] in mixed_roots:
            reasons.append("strict_cluster_has_conflicting_routing_classes")
        if index in collision_indices:
            reasons.append("matches_v6_locked_previous_or_video_reference")
        if index not in selected and not reasons:
            reasons.append("redundant_with_sharper_conservative_cluster_representative")
        manifest_rows.append({
            "candidate_index": index,
            "candidate_origin": candidate["candidate_origin"],
            "image": Path(candidate["image"]).relative_to(ROOT).as_posix(),
            "routing_class": candidate["routing_class"],
            "source_id": candidate["source_id"],
            "production_group": candidate["production_group"],
            "page_url": candidate["page_url"],
            "source_detail": candidate["source_detail"],
            "sha256": candidate["sha256"],
            "phash": f'{int(candidate["phash"]):016x}',
            "dhash": f'{int(candidate["dhash"]):016x}',
            "conservative_cluster_id": conservative_ids[conservative_roots[index]],
            "strict_cluster_id": strict_ids[strict_roots[index]],
            "cross_audit_selected": str(index in selected).lower(),
            "selection_note": "selected" if index in selected else ";".join(reasons),
            "label_status": "routing_candidate_only_not_object_ground_truth",
        })

    def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(REPORT / "candidate_manifest.csv", manifest_rows)
    write_csv(REPORT / "reference_collisions.csv", collision_rows,
              ["candidate_index", "candidate_image", "collision_type", "reference_scope", "reference_image", "phash_distance", "rgb_mae"])
    selected_rows = [row for index, row in enumerate(manifest_rows) if index in selected]
    write_csv(REPORT / "diverse_selected_manifest.csv", selected_rows)

    classes = sorted(ELIGIBLE_CLASSES)
    physical_counts = {name: sum(row["routing_class"] == name for row in manifest_rows) for name in classes}
    selected_counts = {name: sum(row["routing_class"] == name for row in selected_rows) for name in classes}
    production_counts = {
        name: len({row["production_group"] for row in selected_rows if row["routing_class"] == name})
        for name in classes
    }
    summary = {
        "status": "audited_reviewed_candidates_not_merged_not_object_ground_truth",
        "physical_candidate_files": len(candidates),
        "physical_counts_by_routing_class": physical_counts,
        "conservative_visual_groups_phash2_rgb4": len(set(conservative_roots)),
        "strict_visual_groups_phash6_rgb12": len(set(strict_roots)),
        "conservative_confirmed_pairs": conservative_pairs,
        "strict_confirmed_pairs": strict_pairs,
        "strict_mixed_class_groups": len(mixed_roots),
        "existing_reference_images_checked": len(references),
        "reference_signatures_loaded_after_dhash_prefilter": len(shortlist),
        "reference_collisions": len(collision_indices),
        "diverse_selected_files": len(selected_rows),
        "diverse_selected_counts_by_routing_class": selected_counts,
        "independent_production_groups_by_routing_class": production_counts,
        "counting_rule": "report physical files, visual groups, and production groups separately",
        "next_required_step": "object-level annotation and second-pass QA before any training merge",
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
