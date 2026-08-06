"""Build the predeclared semantic-clean medium-correction training view.

The view reuses the already materialized conservative-A samples by index,
removes every replay of 51 image-level semantic failures, and materializes only
the predeclared clean replays/additions as byte-isolated files.  It does not
start training or inspect protected evaluation splits.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "datasets" / "drowning_10k_multisource_v7"
A_REPORT = ROOT / "reports" / "drowning_v8_conservative_ab_views" / "A"
CLEANUP = ROOT / "reports" / "drowning_v8_medium_passive_physical_cleanup_audit_v1" / "physical_image_action_manifest.csv"
ROUND3 = ROOT / "datasets" / "_staging" / "v8_open_water_public_reviewed_round3_v2"
CVAN = ROOT / "datasets" / "_staging" / "v8_cvan_mi364_reviewed_v1"
OUTPUT = ROOT / "datasets" / "_generated" / "drowning_v8_semantic_cleanup_medium_correction_v1"
REPORT = ROOT / "reports" / "drowning_v8_semantic_cleanup_medium_correction_v1"
YAML = ROOT / "data" / "drowning_v8_semantic_cleanup_medium_correction_v1.yaml"

EXPECTED_A_EFFECTIVE = 7612
EXPECTED_A_PHYSICAL = 4785
EXPECTED_REMOVED_PHYSICAL = 51
EXPECTED_REMOVED_EFFECTIVE = 102
EXPECTED_RETAIN_REPLAYS = 47
ROUND3_REPEATS = 4
CVAN_REPEATS = 12
EXPECTED_EFFECTIVE = 7597
EXPECTED_PHYSICAL = 4738
EXPECTED_CLASS_COUNTS = {0: 2697, 1: 1842, 2: 4492}
EXPECTED_VAL_IMAGES = 183
EXPECTED_VAL_LABELS = 183
EXPECTED_VAL_IMAGE_SHA256 = "68716C5794EBC9679140CC0B7F8B8C1EDCF66F5616FFC479D291B03233A90660"
EXPECTED_VAL_LABEL_SHA256 = "40BBEE5B1B386DD702EF3FBF78E541E4C9440D9689E3323360BB6251C087C69F"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def manifest_digest(root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper(), len(files)


def val_snapshot() -> dict[str, object]:
    image_hash, image_count = manifest_digest(V7 / "images" / "val")
    label_hash, label_count = manifest_digest(V7 / "labels" / "val")
    exact = (
        image_count == EXPECTED_VAL_IMAGES
        and label_count == EXPECTED_VAL_LABELS
        and image_hash == EXPECTED_VAL_IMAGE_SHA256
        and label_hash == EXPECTED_VAL_LABEL_SHA256
    )
    return {
        "images": image_count,
        "labels": label_count,
        "image_manifest_sha256": image_hash,
        "label_manifest_sha256": label_hash,
        "exact_match": exact,
    }


def parse_classes(label: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            raise RuntimeError(f"Malformed label line {label}:{line_number}")
        class_id = int(parts[0])
        values = [float(value) for value in parts[1:]]
        if class_id not in {0, 1, 2} or not all(0.0 <= value <= 1.0 for value in values):
            raise RuntimeError(f"Invalid label line {label}:{line_number}")
        counts[class_id] += 1
    return counts


def isolated_jpeg_copy(source: Path, target: Path) -> str:
    data = source.read_bytes()
    if source.suffix.lower() in {".jpg", ".jpeg"} and not data.endswith(b"\xff\xd9"):
        data += b"\xff\xd9"
    target.write_bytes(data)
    return "byte_copy_with_safe_eoi" if len(data) != source.stat().st_size else "byte_copy"


def paired_label(image: Path) -> Path:
    return Path(str(image).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")


def add_replays(
    source_images: list[Path],
    repeats: int,
    prefix: str,
    source_group: str,
    additions_images: Path,
    additions_labels: Path,
    effective_paths: list[Path],
    provenance: list[dict[str, object]],
) -> None:
    for source_index, source_image in enumerate(source_images):
        source_label = paired_label(source_image)
        if not source_label.is_file():
            raise FileNotFoundError(source_label)
        for repeat in range(repeats):
            stem = f"{prefix}_{source_index:03d}_{source_image.stem}__r{repeat:02d}"
            target_image = additions_images / f"{stem}{source_image.suffix.lower()}"
            target_label = additions_labels / f"{stem}.txt"
            method = isolated_jpeg_copy(source_image, target_image)
            shutil.copy2(source_label, target_label)
            effective_paths.append(target_image.resolve())
            provenance.append(
                {
                    "effective_index": len(effective_paths) - 1,
                    "origin": prefix,
                    "source_group": source_group,
                    "source_image": str(source_image.resolve()),
                    "source_label": str(source_label.resolve()),
                    "source_image_sha256": sha256(source_image),
                    "materialized_image": str(target_image.resolve()),
                    "materialized_label": str(target_label.resolve()),
                    "repeat_index": repeat,
                    "materialization": method,
                    "class_counts": ";".join(
                        f"{key}:{value}" for key, value in sorted(parse_classes(target_label).items())
                    ),
                }
            )


def main() -> None:
    if OUTPUT.exists() or REPORT.exists() or YAML.exists():
        raise FileExistsError("Refusing to overwrite semantic cleanup correction view")
    val_before = val_snapshot()
    if not val_before["exact_match"]:
        raise RuntimeError("Frozen development validation snapshot mismatch before build")

    cleanup_rows = list(csv.DictReader(CLEANUP.open(encoding="utf-8-sig")))
    remove_units = {
        row["unit_id"] for row in cleanup_rows if row["eligible_for_next_clean_train"] != "True"
    }
    retain_units = {
        row["unit_id"] for row in cleanup_rows if row["eligible_for_next_clean_train"] == "True"
    }
    if len(remove_units) != EXPECTED_REMOVED_PHYSICAL or len(retain_units) != EXPECTED_RETAIN_REPLAYS:
        raise RuntimeError("Unexpected cleanup decision cardinality")

    a_rows = list(csv.DictReader((A_REPORT / "provenance.csv").open(encoding="utf-8-sig")))
    if len(a_rows) != EXPECTED_A_EFFECTIVE:
        raise RuntimeError("Unexpected conservative-A effective count")
    all_a_units = {row["unit_id"] for row in a_rows}
    if len(all_a_units) != EXPECTED_A_PHYSICAL:
        raise RuntimeError("Unexpected conservative-A physical count")
    if not remove_units | retain_units <= all_a_units:
        raise RuntimeError("Cleanup unit missing from conservative-A provenance")

    OUTPUT.mkdir(parents=True)
    additions_images = OUTPUT / "additions" / "images"
    additions_labels = OUTPUT / "additions" / "labels"
    additions_images.mkdir(parents=True)
    additions_labels.mkdir(parents=True)
    REPORT.mkdir(parents=True)

    effective_paths: list[Path] = []
    provenance: list[dict[str, object]] = []
    removed_effective_rows: list[dict[str, str]] = []
    retained_first_by_unit: dict[str, dict[str, str]] = {}
    for row in a_rows:
        if row["unit_id"] in remove_units:
            removed_effective_rows.append(row)
            continue
        image = Path(row["materialized_image"])
        label = Path(row["materialized_label"])
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(image if not image.is_file() else label)
        effective_paths.append(image.resolve())
        provenance.append(
            {
                "effective_index": len(effective_paths) - 1,
                "origin": "conservative_A_retained",
                "source_group": row["source_group"],
                "source_image": row["source_image"],
                "source_label": row["source_label"],
                "source_image_sha256": row["source_image_sha256"],
                "materialized_image": str(image.resolve()),
                "materialized_label": str(label.resolve()),
                "repeat_index": row["repeat_index"],
                "materialization": "reuse_existing_isolated_path",
                "class_counts": row["class_ids"],
            }
        )
        if row["unit_id"] in retain_units and row["unit_id"] not in retained_first_by_unit:
            retained_first_by_unit[row["unit_id"]] = row

    if len(removed_effective_rows) != EXPECTED_REMOVED_EFFECTIVE:
        raise RuntimeError(f"Expected 102 removed effective rows, observed {len(removed_effective_rows)}")
    if len(retained_first_by_unit) != EXPECTED_RETAIN_REPLAYS:
        raise RuntimeError("Could not locate one replay source for every retained unit")

    retained_images = [Path(retained_first_by_unit[key]["materialized_image"]) for key in sorted(retained_first_by_unit)]
    add_replays(
        retained_images,
        1,
        "reviewed_medium_replay",
        "legacy_reviewed_medium_high_confidence",
        additions_images,
        additions_labels,
        effective_paths,
        provenance,
    )
    round3_images = sorted(path for path in (ROUND3 / "images").iterdir() if path.is_file())
    if len(round3_images) != 1:
        raise RuntimeError("Expected exactly one reviewed round-3 image")
    add_replays(
        round3_images,
        ROUND3_REPEATS,
        "round3_passive",
        "WMC_121112_M_JR941_004",
        additions_images,
        additions_labels,
        effective_paths,
        provenance,
    )
    cvan_images = sorted(path for path in (CVAN / "images").iterdir() if path.is_file())
    if len(cvan_images) != 3:
        raise RuntimeError("Expected exactly three reviewed CVAN images")
    add_replays(
        cvan_images,
        CVAN_REPEATS,
        "cvan_mi364",
        "CVAN_MI_364_single_1989_training_event",
        additions_images,
        additions_labels,
        effective_paths,
        provenance,
    )

    if len(effective_paths) != EXPECTED_EFFECTIVE:
        raise RuntimeError(f"Expected {EXPECTED_EFFECTIVE} samples, observed {len(effective_paths)}")
    class_counts: Counter[int] = Counter()
    for image in effective_paths:
        label = paired_label(image)
        if not label.is_file():
            raise FileNotFoundError(label)
        class_counts.update(parse_classes(label))
    if dict(sorted(class_counts.items())) != EXPECTED_CLASS_COUNTS:
        raise RuntimeError(f"Unexpected class counts: {dict(class_counts)}")

    train_index = REPORT / "train_semantic_cleanup_medium_correction_v1.txt"
    train_index.write_text("\n".join(str(path) for path in effective_paths) + "\n", encoding="utf-8")
    with (REPORT / "provenance.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(provenance[0]))
        writer.writeheader()
        writer.writerows(provenance)
    with (REPORT / "removed_effective_rows.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(removed_effective_rows[0]))
        writer.writeheader()
        writer.writerows(removed_effective_rows)

    YAML.write_text(
        "\n".join(
            [
                f"path: {V7.as_posix()}",
                f"train: {train_index.as_posix()}",
                "val: images/val",
                "nc: 3",
                "names: [active_drowning, passive_drowning, swimming]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    val_after = val_snapshot()
    if val_after != val_before or not val_after["exact_match"]:
        raise RuntimeError("Frozen validation changed during view build")

    summary = {
        "status": "SEMANTIC_CLEANUP_MEDIUM_CORRECTION_VIEW_GATE_PASSED_NOT_TRAINED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_A_effective_samples": EXPECTED_A_EFFECTIVE,
        "base_A_physical_images": EXPECTED_A_PHYSICAL,
        "removed_physical_images": len(remove_units),
        "removed_effective_samples": len(removed_effective_rows),
        "retained_medium_physical_replays": len(retained_images),
        "round3_effective_replays": len(round3_images) * ROUND3_REPEATS,
        "cvan_effective_replays": len(cvan_images) * CVAN_REPEATS,
        "effective_train_samples": len(effective_paths),
        "unique_physical_images": EXPECTED_PHYSICAL,
        "effective_class_instances": {str(key): class_counts[key] for key in range(3)},
        "train_index": str(train_index.resolve()),
        "train_index_sha256": sha256(train_index),
        "yaml": str(YAML.resolve()),
        "yaml_sha256": sha256(YAML),
        "frozen_val_before": val_before,
        "frozen_val_after": val_after,
        "frozen_val_unchanged": True,
        "protected_splits_accessed": False,
        "training_started": False,
        "gate_pass": True,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
