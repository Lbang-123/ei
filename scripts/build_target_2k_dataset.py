#!/usr/bin/env python3
"""Materialize the audited 2,000-image drowning dataset.

The canonical validation and test sets stay byte-for-byte unchanged. Exactly
691 externally sourced images are added to training with session-level caps,
visual drowning-mode decisions, and ensemble-conflict rejection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from build_curated_expansion import IMAGE_SUFFIXES, source_group, transfer


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "active_drowning", 1: "passive_drowning", 2: "swimming"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, default=ROOT / "datasets" / "drowning_clean")
    parser.add_argument(
        "--staging-manifest",
        type=Path,
        default=ROOT / "datasets" / "staging" / "mibugi_v6_2000" / "staging_manifest.csv",
    )
    parser.add_argument(
        "--triage", type=Path, default=ROOT / "reports" / "mibugi_drowning_triage.csv"
    )
    parser.add_argument(
        "--group-index",
        type=Path,
        default=ROOT / "reports" / "mibugi_group_review_session_strict" / "group_review_index.csv",
    )
    parser.add_argument(
        "--decisions", type=Path, default=ROOT / "data" / "mibugi_session_decisions.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets" / "drowning_2k_curated"
    )
    parser.add_argument(
        "--data-yaml", type=Path, default=ROOT / "data" / "drowning_2k_curated.yaml"
    )
    parser.add_argument("--active-target", type=int, default=232)
    parser.add_argument("--passive-target", type=int, default=188)
    parser.add_argument("--swimming-target", type=int, default=271)
    parser.add_argument("--active-cap", type=int, default=16)
    parser.add_argument("--passive-cap", type=int, default=18)
    parser.add_argument("--swimming-cap", type=int, default=6)
    parser.add_argument("--review-index", type=Path)
    parser.add_argument("--corrections", type=Path)
    parser.add_argument(
        "--positive-order",
        choices=("confidence", "spread"),
        default="confidence",
        help="Order positive frames inside each confidence tier by score or temporal spread.",
    )
    parser.add_argument("--dataset-version", default="drowning_2k_curated_v1")
    parser.add_argument("--mode", choices=("copy", "hardlink"), default="hardlink")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.resolve().open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def spread_order(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return a deterministic centre/edge-spread ordering for sequential frames."""
    ordered = sorted(rows, key=lambda row: row["original_image"].lower())
    if len(ordered) < 3:
        return ordered
    indices: list[int] = []
    left, right = 0, len(ordered) - 1
    middle = (left + right) // 2
    indices.append(middle)
    while len(indices) < len(ordered):
        if left not in indices:
            indices.append(left)
        if right not in indices:
            indices.append(right)
        left += 1
        right -= 1
    return [ordered[index] for index in indices[: len(ordered)]]


def priority_order(rows: list[dict[str, str]], spread_tiers: bool = False) -> list[dict[str, str]]:
    tiers = ("high_confidence_candidate", "medium_confidence_candidate", "unresolved")
    result: list[dict[str, str]] = []
    for tier in tiers:
        bucket = [row for row in rows if row["triage_tier"] == tier]
        if spread_tiers:
            bucket = spread_order(bucket)
        elif tier != "unresolved":
            bucket.sort(
                key=lambda row: (
                    -int(row["active_votes"] or 0) - int(row["passive_votes"] or 0),
                    -float(row["winner_mean_confidence"] or 0),
                    row["original_image"].lower(),
                )
            )
        else:
            bucket = spread_order(bucket)
        result.extend(bucket)
    return result


def round_robin_select(
    grouped: dict[str, list[dict[str, str]]], target: int, cap: int, use_priority: bool,
    spread_priority_tiers: bool = False,
) -> list[dict[str, str]]:
    ordered_groups = {
        group: (priority_order(rows, spread_priority_tiers) if use_priority else spread_order(rows))
        for group, rows in sorted(grouped.items())
    }
    capacity = sum(min(cap, len(rows)) for rows in ordered_groups.values())
    if capacity < target:
        raise ValueError(f"Selection capacity {capacity} is below target {target} at cap {cap}")
    selected: list[dict[str, str]] = []
    for layer in range(cap):
        for group, rows in ordered_groups.items():
            if layer < len(rows):
                row = dict(rows[layer])
                row["selection_source_group"] = group
                selected.append(row)
                if len(selected) == target:
                    return selected
    raise AssertionError("Round-robin selection failed to reach its target")


def load_session_decisions(index_path: Path, decisions_path: Path) -> dict[str, str]:
    index_rows = read_csv(index_path)
    id_to_group = {int(row["group_id"].lstrip("G")): row["source_group"] for row in index_rows}
    decisions = json.loads(decisions_path.resolve().read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for key, class_name in (
        ("active_drowning_group_ids", "active_drowning"),
        ("passive_drowning_group_ids", "passive_drowning"),
    ):
        for group_id in decisions[key]:
            if group_id not in id_to_group:
                raise KeyError(f"Unknown reviewed group id: G{group_id:04d}")
            group = id_to_group[group_id]
            if group in mapping:
                raise ValueError(f"Conflicting session decision for {group}")
            mapping[group] = class_name
    return mapping


def load_review_corrections(
    review_index_path: Path | None, corrections_path: Path | None
) -> tuple[set[str], dict[str, str], dict[str, str], dict[str, int]]:
    if review_index_path is None and corrections_path is None:
        return set(), {}, {}, {"excluded": 0, "relabeled": 0, "group_overrides": 0}
    if review_index_path is None or corrections_path is None:
        raise ValueError("--review-index and --corrections must be supplied together")
    review_rows = read_csv(review_index_path)
    by_id = {int(row["review_id"].lstrip("U")): row["original_image"] for row in review_rows}
    config = json.loads(corrections_path.resolve().read_text(encoding="utf-8"))

    def names(review_ids: list[int]) -> set[str]:
        missing = [review_id for review_id in review_ids if review_id not in by_id]
        if missing:
            raise KeyError(f"Unknown unresolved review ids: {missing}")
        return {by_id[review_id] for review_id in review_ids}

    excluded = names(config.get("exclude_review_ids", []))
    relabel: dict[str, str] = {}
    for key, class_name in (
        ("relabel_active_review_ids", "active_drowning"),
        ("relabel_passive_review_ids", "passive_drowning"),
    ):
        for original_image in names(config.get(key, [])):
            if original_image in relabel:
                raise ValueError(f"Conflicting relabel correction for {original_image}")
            relabel[original_image] = class_name
    group_override: dict[str, str] = {}
    for item in config.get("session_group_ranges", []):
        for review_id in range(int(item["start"]), int(item["end"]) + 1):
            if review_id not in by_id:
                raise KeyError(f"Unknown unresolved review id: U{review_id:03d}")
            group_override[by_id[review_id]] = str(item["group"])
    return excluded, relabel, group_override, {
        "excluded": len(excluded), "relabeled": len(relabel),
        "group_overrides": len(group_override),
    }


def rewrite_positive_label(source: Path, destination: Path, positive_class: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    lines: list[str] = []
    for raw in source.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip():
            continue
        fields = raw.split()
        source_class = int(fields[0])
        target_class = positive_class if source_class == 0 else 2
        fields[0] = str(target_class)
        lines.append(" ".join(fields))
        counts[target_class] += 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def label_counts(path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        if raw.strip():
            counts[int(raw.split()[0])] += 1
    return counts


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Output or temporary directory already exists: {output}")
    if args.active_target + args.passive_target + args.swimming_target != 691:
        raise ValueError("External targets must sum to exactly 691")

    staging = read_csv(args.staging_manifest)
    staged_by_original = {row["original_image"]: row for row in staging}
    triage = read_csv(args.triage)
    session_decisions = load_session_decisions(args.group_index, args.decisions)
    excluded_images, relabel_images, group_overrides, correction_counts = load_review_corrections(
        args.review_index, args.corrections
    )

    positive_groups: dict[str, dict[str, list[dict[str, str]]]] = {
        "active_drowning": defaultdict(list),
        "passive_drowning": defaultdict(list),
    }
    conflict_count = 0
    for row in triage:
        if row["original_image"] in excluded_images:
            continue
        decision = session_decisions.get(row["source_group"])
        if decision is None:
            continue
        manual_relabel = relabel_images.get(row["original_image"])
        if manual_relabel is not None:
            decision = manual_relabel
        elif row["triage_tier"] != "unresolved" and row["candidate_class"] != decision:
            conflict_count += 1
            continue
        stage = staged_by_original.get(row["original_image"])
        if stage is None:
            raise KeyError(f"Triage row missing from staging manifest: {row['original_image']}")
        combined = dict(stage)
        combined.update(row)
        combined["manual_class"] = decision
        corrected_group = group_overrides.get(row["original_image"], row["source_group"])
        positive_groups[decision][corrected_group].append(combined)

    active = round_robin_select(
        positive_groups["active_drowning"], args.active_target, args.active_cap, True,
        args.positive_order == "spread",
    )
    passive = round_robin_select(
        positive_groups["passive_drowning"], args.passive_target, args.passive_cap, True,
        args.positive_order == "spread",
    )
    swimming_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in staging:
        if row["status"] == "accepted" and row["source_classes"] == "Swimming":
            swimming_groups[source_group(row["original_image"])].append(row)
    swimming = round_robin_select(swimming_groups, args.swimming_target, args.swimming_cap, False)

    selected = [("active_drowning", row) for row in active]
    selected += [("passive_drowning", row) for row in passive]
    selected += [("swimming", row) for row in swimming]

    manifest: list[dict[str, str]] = []
    image_counts: Counter[str] = Counter()
    instance_counts: Counter[int] = Counter()
    canonical_hashes: dict[str, dict[str, str]] = {"val": {}, "test": {}}
    external_session_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    try:
        canonical = args.canonical.resolve()
        for split in ("train", "val", "test"):
            for image_path in sorted((canonical / "images" / split).iterdir()):
                if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                label_path = canonical / "labels" / split / f"{image_path.stem}.txt"
                destination_image = temporary / "images" / split / image_path.name
                destination_label = temporary / "labels" / split / label_path.name
                transfer(image_path, destination_image, args.mode)
                transfer(label_path, destination_label, args.mode)
                image_counts[split] += 1
                instance_counts.update(label_counts(label_path))
                if split in canonical_hashes:
                    canonical_hashes[split][image_path.name] = sha256(image_path)
                manifest.append({
                    "split": split, "origin": "canonical", "assigned_class": "",
                    "source_group": "", "selection_tier": "canonical", "original_image": "",
                    "image": f"images/{split}/{image_path.name}",
                    "label": f"labels/{split}/{label_path.name}", "license": "",
                    "source_url": "",
                })

        destination_names = {
            path.name.lower() for path in (temporary / "images" / "train").iterdir()
        }
        for assigned_class, row in selected:
            source_image = Path(row["staged_image"])
            source_label = Path(row["staged_label"])
            if not source_image.is_file() or not source_label.is_file():
                raise FileNotFoundError(f"Missing staged pair for {row['original_image']}")
            if source_image.name.lower() in destination_names:
                raise ValueError(f"Filename collision: {source_image.name}")
            destination_names.add(source_image.name.lower())
            destination_image = temporary / "images" / "train" / source_image.name
            destination_label = temporary / "labels" / "train" / source_label.name
            transfer(source_image, destination_image, args.mode)
            if assigned_class == "swimming":
                transfer(source_label, destination_label, args.mode)
                new_counts = label_counts(source_label)
                tier = "direct_class_mapping"
            else:
                positive_class = 0 if assigned_class == "active_drowning" else 1
                new_counts = rewrite_positive_label(source_label, destination_label, positive_class)
                tier = row["triage_tier"]
            image_counts["train"] += 1
            instance_counts.update(new_counts)
            tier_counts[tier] += 1
            manifest.append({
                "split": "train", "origin": row["source_name"],
                "assigned_class": assigned_class,
                "source_group": row["selection_source_group"], "selection_tier": tier,
                "original_image": row["original_image"],
                "image": f"images/train/{source_image.name}",
                "label": f"labels/train/{source_label.name}", "license": row["license"],
                "source_url": row["source_url"],
            })

        for class_name, rows in (("active_drowning", active), ("passive_drowning", passive), ("swimming", swimming)):
            external_session_counts[class_name] = len({row["selection_source_group"] for row in rows})

        if dict(image_counts) != {"train": 1620, "val": 183, "test": 197}:
            raise AssertionError(f"Unexpected split counts: {dict(image_counts)}")
        for split in ("val", "test"):
            for name, expected_hash in canonical_hashes[split].items():
                if sha256(temporary / "images" / split / name) != expected_hash:
                    raise AssertionError(f"Canonical {split} image changed: {name}")

        manifest_path = temporary / "curation_manifest.csv"
        with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        metadata = {
            "dataset_version": args.dataset_version,
            "total_images": sum(image_counts.values()),
            "image_counts": dict(image_counts),
            "external_images_added_to_train": len(selected),
            "external_image_targets": {
                "active_drowning": len(active), "passive_drowning": len(passive),
                "swimming": len(swimming),
            },
            "external_unique_capture_sessions": dict(external_session_counts),
            "external_unique_capture_sessions_total": len(
                {row["selection_source_group"] for _, row in selected}
            ),
            "external_session_caps": {
                "active_drowning": args.active_cap, "passive_drowning": args.passive_cap,
                "swimming": args.swimming_cap,
            },
            "excluded_ensemble_conflicts_in_reviewed_sessions": conflict_count,
            "selection_tier_counts": dict(tier_counts),
            "instance_counts": {CLASS_NAMES[key]: instance_counts[key] for key in CLASS_NAMES},
            "canonical_validation_and_test_unchanged": True,
            "external_license": "CC BY 4.0",
            "external_source_url": "https://universe.roboflow.com/drowing-detect/drowning-detect-fvwia/dataset/6",
            "decisions_file": str(args.decisions.resolve()),
            "triage_file": str(args.triage.resolve()),
            "review_corrections": correction_counts,
            "corrections_file": str(args.corrections.resolve()) if args.corrections else "",
            "positive_order": args.positive_order,
        }
        (temporary / "dataset_info.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.rename(output)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    data_yaml = (
        "# Audited 2,000-image drowning dataset; external training images are CC BY 4.0\n"
        f"path: {output.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        "nc: 3\nnames:\n  0: active_drowning\n  1: passive_drowning\n  2: swimming\n"
    )
    args.data_yaml.resolve().write_text(data_yaml, encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
