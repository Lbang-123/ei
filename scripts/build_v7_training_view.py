"""Build the immutable v7 train-only expansion and its replay index.

The script copies v6 into a new dataset root, appends the frozen v7 candidates
to ``train`` only, verifies byte-for-byte equality of every evaluation file,
and creates the effective training index used by the controlled fine-tune.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test", "external_val")


def sha256(path: Path) -> str:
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
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest().upper(), len(files)


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def count_instances(label_dir: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for label in sorted(label_dir.glob("*.txt")):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    return counts


def copy_tree_exact(source: Path, target: Path) -> None:
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty target: {target}")
    shutil.copytree(source, target, dirs_exist_ok=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-v6", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output-v7", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--base-repeats", type=int, default=2)
    parser.add_argument("--figshare-repeats", type=int, default=1)
    parser.add_argument("--wang-repeats", type=int, default=1)
    parser.add_argument("--v7-repeats", type=int, default=4)
    args = parser.parse_args()

    source = args.source_v6.resolve()
    frozen = args.frozen.resolve()
    output = args.output_v7.resolve()
    report = args.report_dir.resolve()
    yaml_path = args.yaml.resolve()

    if output.exists():
        raise RuntimeError(f"Target already exists; no mutation performed: {output}")
    report.mkdir(parents=True, exist_ok=True)
    copy_tree_exact(source, output)

    frozen_images = image_files(frozen / "images")
    if len(frozen_images) != 277:
        raise RuntimeError(f"Expected 277 frozen images, found {len(frozen_images)}")

    for image in frozen_images:
        label = frozen / "labels" / f"{image.stem}.txt"
        if not label.is_file():
            raise RuntimeError(f"Missing frozen label: {label}")
        target_image = output / "images" / "train" / image.name
        target_label = output / "labels" / "train" / label.name
        if target_image.exists() or target_label.exists():
            raise RuntimeError(f"Frozen filename collision: {image.name}")
        shutil.copy2(image, target_image)
        shutil.copy2(label, target_label)
        if sha256(image) != sha256(target_image) or sha256(label) != sha256(target_label):
            raise RuntimeError(f"Copy hash mismatch: {image.name}")

    evaluation = {}
    for split in ("val", "test", "external_val"):
        src_root = source / "images" / split
        dst_root = output / "images" / split
        src_label_root = source / "labels" / split
        dst_label_root = output / "labels" / split
        src_image_digest, src_image_count = manifest_digest(src_root)
        dst_image_digest, dst_image_count = manifest_digest(dst_root)
        src_label_digest, src_label_count = manifest_digest(src_label_root)
        dst_label_digest, dst_label_count = manifest_digest(dst_label_root)
        unchanged = (
            src_image_digest == dst_image_digest
            and src_label_digest == dst_label_digest
            and src_image_count == dst_image_count
            and src_label_count == dst_label_count
        )
        if not unchanged:
            raise RuntimeError(f"Evaluation split changed during copy: {split}")
        evaluation[split] = {
            "images": src_image_count,
            "labels": src_label_count,
            "image_manifest_sha256": src_image_digest,
            "label_manifest_sha256": src_label_digest,
            "unchanged_from_v6": True,
        }

    all_train = image_files(output / "images" / "train")
    v7_names = {path.name for path in frozen_images}
    v7_images = [path for path in all_train if path.name in v7_names]
    figshare = [path for path in all_train if path.name.startswith("figshare_")]
    wang = [path for path in all_train if path.name.startswith("wang2628_")]
    base = [
        path
        for path in all_train
        if path.name not in v7_names
        and not path.name.startswith(("figshare_", "wang2628_"))
    ]
    effective = (
        base * args.base_repeats
        + figshare * args.figshare_repeats
        + wang * args.wang_repeats
        + v7_images * args.v7_repeats
    )
    index_path = report / "train_replay_v7.txt"
    index_path.write_text(
        "\n".join(path.as_posix() for path in effective) + "\n",
        encoding="utf-8",
    )

    yaml_text = (
        f"path: {output.as_posix()}\n"
        f"train: {index_path.as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n"
    )
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")

    instance_counts = count_instances(output / "labels" / "train")
    summary = {
        "status": "V7_TRAIN_VIEW_READY_NOT_TRAINED",
        "source_v6": str(source),
        "frozen_candidates": str(frozen),
        "output_v7": str(output),
        "physical_train_images": len(all_train),
        "physical_train_labels": len(list((output / "labels" / "train").glob("*.txt"))),
        "physical_train_instances": {
            "active_drowning": instance_counts[0],
            "passive_drowning": instance_counts[1],
            "swimming": instance_counts[2],
        },
        "effective_epoch_groups": {
            "base": {"images": len(base), "repeats": args.base_repeats},
            "figshare": {"images": len(figshare), "repeats": args.figshare_repeats},
            "wang": {"images": len(wang), "repeats": args.wang_repeats},
            "v7_frozen": {"images": len(v7_images), "repeats": args.v7_repeats},
        },
        "effective_epoch_samples": len(effective),
        "v7_effective_fraction": round(len(v7_images) * args.v7_repeats / len(effective), 8),
        "train_index": str(index_path),
        "train_index_sha256": sha256(index_path),
        "data_yaml": str(yaml_path),
        "evaluation_splits": evaluation,
        "locked_confirmatory_mutated": False,
        "policy": "v6 replay policy retained; frozen v7 candidates added to train only at 4x replay",
    }
    summary_path = report / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
