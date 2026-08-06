"""Build a minimal V7-plus-reviewed-passive-stills development view.

The existing materialized V7 training index is preserved byte-for-byte in
order.  Independently reviewed passive-drowning stills are then
materialized under unique paths at a declared replay factor.  Only the frozen
V7 validation split is exposed by the generated YAML; test, external and
locked splits are deliberately absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "datasets" / "drowning_10k_multisource_v7"
V7_INDEX = ROOT / "reports" / "drowning_v7_training_view" / "train_materialized_v7.txt"
MANUAL_PACKS = (
    ROOT / "datasets" / "_staging" / "v8_manual_passive_stills_v1",
    ROOT / "datasets" / "_staging" / "v8_public_passive_stills_reviewed_v1",
    ROOT / "datasets" / "_staging" / "v8_public_passive_stills_reviewed_round2_v1",
)
ROUND3_PACK = (
    ROOT / "datasets" / "_staging" / "v8_open_water_public_reviewed_round3_v2"
)

EXPECTED_V7_INDEX_LINES = 11_994
EXPECTED_V7_INDEX_SHA256 = "EAED842C3E26BD60734665516A8EA44FCA9B61EE99735D9C2F8AF964C007BD82"
EXPECTED_MANUAL_IMAGES = 7
EXPECTED_VAL_IMAGES = 183
EXPECTED_VAL_LABELS = 183
EXPECTED_VAL_IMAGE_SHA256 = "68716C5794EBC9679140CC0B7F8B8C1EDCF66F5616FFC479D291B03233A90660"
EXPECTED_VAL_LABEL_SHA256 = "40BBEE5B1B386DD702EF3FBF78E541E4C9440D9689E3323360BB6251C087C69F"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, choices=(8, 16), default=8)
    parser.add_argument("--tag", default="x8")
    parser.add_argument(
        "--include-round3",
        action="store_true",
        help="Also include the independently reviewed round-3 passive still.",
    )
    return parser.parse_args()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def files_under(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def manifest_digest(root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = files_under(root)
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper(), len(files)


def parse_passive_label(path: Path) -> tuple[int, Counter[int]]:
    rows = 0
    counts: Counter[int] = Counter()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise RuntimeError(f"Invalid YOLO row at {path}:{line_number}")
        try:
            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise RuntimeError(f"Non-numeric YOLO row at {path}:{line_number}") from exc
        if class_id != 1:
            raise RuntimeError(f"Manual pack must be class 1 only: {path}:{line_number}")
        if any(value < 0.0 or value > 1.0 for value in coords):
            raise RuntimeError(f"Out-of-range box at {path}:{line_number}")
        if coords[2] <= 0.0 or coords[3] <= 0.0:
            raise RuntimeError(f"Non-positive box at {path}:{line_number}")
        rows += 1
        counts[class_id] += 1
    if not rows:
        raise RuntimeError(f"Empty manual label: {path}")
    return rows, counts


def materialize(source: Path, target: Path) -> str:
    # Training/cache code may repair image files in place.  Copies are
    # mandatory here so a downstream validator can never mutate provenance
    # sources or reviewed annotation packages through a hardlink.
    shutil.copy2(source, target)
    return "copy2_source_immutable"


def main() -> None:
    args = parse_args()
    if args.tag.lower() in {"test", "external", "locked"}:
        raise RuntimeError("Forbidden output tag")

    output = ROOT / "datasets" / "_generated" / f"drowning_v8_minimal_additive_{args.tag}"
    report = ROOT / "reports" / f"drowning_v8_minimal_additive_{args.tag}"
    yaml_path = ROOT / "data" / f"drowning_v8_minimal_additive_{args.tag}_development.yaml"
    manual_packs = MANUAL_PACKS + ((ROUND3_PACK,) if args.include_round3 else ())
    expected_manual_images = EXPECTED_MANUAL_IMAGES + (1 if args.include_round3 else 0)
    for path in (output, report, yaml_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    val_image_hash, val_image_count = manifest_digest(V7 / "images" / "val")
    val_label_hash, val_label_count = manifest_digest(V7 / "labels" / "val")
    fixed_val_ok = (
        val_image_count == EXPECTED_VAL_IMAGES
        and val_label_count == EXPECTED_VAL_LABELS
        and val_image_hash == EXPECTED_VAL_IMAGE_SHA256
        and val_label_hash == EXPECTED_VAL_LABEL_SHA256
    )
    if not fixed_val_ok:
        raise RuntimeError("Frozen validation split hash/count mismatch")

    index_bytes = V7_INDEX.read_bytes()
    if sha256_bytes(index_bytes) != EXPECTED_V7_INDEX_SHA256:
        raise RuntimeError("V7 materialized index hash mismatch")
    base_lines = [line.strip() for line in index_bytes.decode("utf-8").splitlines() if line.strip()]
    if len(base_lines) != EXPECTED_V7_INDEX_LINES or len(set(base_lines)) != len(base_lines):
        raise RuntimeError("Unexpected V7 materialized index size or duplicate path")
    forbidden = ("/test/", "\\test\\", "external", "locked")
    if any(any(token in line.lower() for token in forbidden) for line in base_lines):
        raise RuntimeError("Forbidden split reference in V7 training index")

    reference_hashes: dict[str, str] = {}
    for split in ("train", "val"):
        for image in sorted((V7 / "images" / split).iterdir()):
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                reference_hashes.setdefault(sha256_file(image), f"v7/{split}/{image.name}")

    manual: list[tuple[str, Path, Path, str, int]] = []
    seen_manual_hashes: dict[str, str] = {}
    for pack in manual_packs:
        images = sorted(
            path for path in (pack / "images").rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        for image in images:
            label = pack / "labels" / image.relative_to(pack / "images").with_suffix(".txt")
            if not label.is_file():
                raise RuntimeError(f"Missing manual label: {label}")
            row_count, _ = parse_passive_label(label)
            image_hash = sha256_file(image)
            if image_hash in reference_hashes:
                raise RuntimeError(f"Manual image duplicates {reference_hashes[image_hash]}: {image}")
            if image_hash in seen_manual_hashes:
                raise RuntimeError(f"Duplicate manual image: {image} and {seen_manual_hashes[image_hash]}")
            seen_manual_hashes[image_hash] = str(image)
            manual.append((pack.name, image, label, image_hash, row_count))
    if len(manual) != expected_manual_images:
        raise RuntimeError(f"Expected {expected_manual_images} manual images, found {len(manual)}")

    image_dir = output / "images" / "train"
    label_dir = output / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    report.mkdir(parents=True)

    added_lines: list[str] = []
    manifest: list[dict[str, object]] = []
    methods: Counter[str] = Counter()
    added_instances = 0
    for source_index, (pack_name, image, label, image_hash, row_count) in enumerate(manual):
        for replay in range(args.repeat):
            stem = f"v8add_{source_index:02d}_r{replay:02d}_{image_hash[:10].lower()}"
            target_image = image_dir / f"{stem}{image.suffix.lower()}"
            target_label = label_dir / f"{stem}.txt"
            methods[materialize(image, target_image)] += 1
            methods[materialize(label, target_label)] += 1
            added_lines.append(target_image.resolve().as_posix())
            added_instances += row_count
            manifest.append(
                {
                    "source_index": source_index,
                    "replay_index": replay,
                    "package": pack_name,
                    "source_image": str(image.resolve()),
                    "source_label": str(label.resolve()),
                    "source_image_sha256": image_hash,
                    "source_label_sha256": sha256_file(label),
                    "materialized_image": str(target_image.resolve()),
                    "materialized_label": str(target_label.resolve()),
                    "class": 1,
                    "instances": row_count,
                }
            )

    train_index = report / "train_materialized_v7_plus_reviewed_passive.txt"
    combined_lines = base_lines + added_lines
    train_payload = ("\n".join(combined_lines) + "\n").encode("utf-8")
    train_index.write_bytes(train_payload)

    yaml_text = (
        f"path: {V7.resolve().as_posix()}\n"
        f"train: {train_index.resolve().as_posix()}\n"
        "val: images/val\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    summary = {
        "status": "V8_MINIMAL_ADDITIVE_VIEW_READY_NOT_TRAINED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": f"V7 materialized index preserved; {len(manual)} reviewed passive stills replayed at one declared factor",
        "repeat": args.repeat,
        "v7_index": str(V7_INDEX.resolve()),
        "v7_index_lines": len(base_lines),
        "v7_index_sha256": sha256_bytes(index_bytes),
        "manual_unique_images": len(manual),
        "manual_materialized_samples": len(added_lines),
        "manual_materialized_passive_instances": added_instances,
        "effective_epoch_samples": len(combined_lines),
        "manual_effective_fraction": len(added_lines) / len(combined_lines),
        "materialization_methods_images_and_labels": dict(methods),
        "train_index": str(train_index.resolve()),
        "train_index_sha256": sha256_bytes(train_payload),
        "data_yaml": str(yaml_path.resolve()),
        "fixed_val": {
            "images": val_image_count,
            "labels": val_label_count,
            "image_manifest_sha256": val_image_hash,
            "label_manifest_sha256": val_label_hash,
            "exact_match": fixed_val_ok,
        },
        "forbidden_splits_exposed": False,
        "manual_packages": [str(path.resolve()) for path in manual_packs],
        "manual_manifest": str((report / "manual_replay_manifest.json").resolve()),
    }
    (report / "manual_replay_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (report / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
