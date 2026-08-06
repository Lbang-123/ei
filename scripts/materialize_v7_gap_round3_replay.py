"""Append unique-path replay copies of the audited round-3 gap set to v7 replay."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE_INDEX = ROOT / "reports" / "drowning_v7_training_view" / "train_materialized_v7.txt"
SOURCE = ROOT / "datasets" / "_staging" / "v7_gap_round3_frozen_v2"
OUTPUT = ROOT / "datasets" / "_generated" / "drowning_v7_gap_round3_replay_x10"
REPORT = ROOT / "reports" / "drowning_v7_gap_round3_training_view_x10"
YAML = ROOT / "data" / "drowning_10k_multisource_v7_gap_round3_replay_x10.yaml"
V7 = ROOT / "datasets" / "drowning_10k_multisource_v7"
REPEATS = 10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    index = max(i for i, part in enumerate(parts) if part == "images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def link_or_copy(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def main() -> None:
    if OUTPUT.exists() or REPORT.exists() or YAML.exists():
        raise FileExistsError("Round-3 replay output exists; refusing to overwrite")
    base = [
        Path(line.strip()).resolve()
        for line in BASE_INDEX.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(base) != 11994 or len(set(base)) != 11994:
        raise RuntimeError(f"Expected 11,994 unique v7 replay paths, got {len(base)} / {len(set(base))}")
    for image in base:
        if not image.is_file() or not label_path(image).is_file():
            raise FileNotFoundError(image)
    candidates = sorted(path for path in (SOURCE / "images").iterdir() if path.suffix.lower() == ".jpg")
    if len(candidates) != 17:
        raise RuntimeError(f"Expected 17 audited gap images, found {len(candidates)}")

    methods: Counter[str] = Counter()
    materialized = []
    instance_counts: Counter[int] = Counter()
    for repeat in range(REPEATS):
        for index, image in enumerate(candidates):
            source_label = label_path(image)
            stem = f"gap3_r{repeat:02d}_{index:03d}"
            target_image = OUTPUT / "images" / "train" / f"{stem}.jpg"
            target_label = OUTPUT / "labels" / "train" / f"{stem}.txt"
            methods[link_or_copy(image, target_image)] += 1
            methods[link_or_copy(source_label, target_label)] += 1
            if sha256(image) != sha256(target_image) or sha256(source_label) != sha256(target_label):
                raise RuntimeError(f"Replay materialization hash mismatch: {image}")
            for line in source_label.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    instance_counts[int(line.split()[0])] += 1
            materialized.append(target_image)

    combined = base + materialized
    expected = len(base) + len(candidates) * REPEATS
    if len(combined) != expected or len(set(combined)) != expected:
        raise RuntimeError(f"Unexpected combined replay count: {len(combined)} / {len(set(combined))}")
    REPORT.mkdir(parents=True)
    index_path = REPORT / "train_materialized_v7_gap_round3.txt"
    index_path.write_text("\n".join(path.as_posix() for path in combined) + "\n", encoding="utf-8")
    YAML.write_text(
        f"path: {V7.as_posix()}\n"
        f"train: {index_path.as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n",
        encoding="utf-8",
    )
    summary = {
        "status": "V7_GAP_ROUND3_REPLAY_READY_NOT_TRAINED",
        "base_v7_effective_unique_paths": len(base),
        "gap_physical_images": len(candidates),
        "gap_repeats": REPEATS,
        "gap_materialized_unique_paths": len(materialized),
        "gap_effective_instances": {
            "passive_drowning": instance_counts[1],
            "swimming": instance_counts[2],
        },
        "total_effective_epoch_samples": len(combined),
        "gap_effective_fraction": round(len(materialized) / len(combined), 8),
        "combined_index": index_path.as_posix(),
        "combined_index_sha256": sha256(index_path),
        "materialization_methods": dict(methods),
        "data_yaml": YAML.as_posix(),
        "evaluation_splits_mutated": False,
        "locked_confirmatory_mutated": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
