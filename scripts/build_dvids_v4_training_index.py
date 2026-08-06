#!/usr/bin/env python3
"""Create a reproducible training-only oversampling index for DVIDS v4."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "drowning_2k_plus_dvids_active_v4"
INDEX = ROOT / "data" / "drowning_2k_plus_dvids_active_v4_train_x4.txt"
YAML = ROOT / "data" / "drowning_2k_plus_dvids_active_v4_x4.yaml"
REPORT = ROOT / "reports" / "dvids_active_v4" / "training_index_x4.json"
REPEATS = 4


def main() -> None:
    if INDEX.exists() or YAML.exists() or REPORT.exists():
        raise FileExistsError("x4 training-index outputs already exist")
    images = sorted((DATASET / "images" / "train").glob("*"))
    additions = [path for path in images if path.name.startswith("dvids_")]
    originals = [path for path in images if path not in additions]
    if not additions:
        raise RuntimeError("no DVIDS additions found")

    indexed = originals + additions * REPEATS
    INDEX.write_text(
        "\n".join(path.resolve().as_posix() for path in indexed) + "\n",
        encoding="utf-8",
    )
    YAML.write_text(
        f"path: {DATASET.as_posix()}\n"
        f"train: {INDEX.as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: [active_drowning, passive_drowning, swimming]\n",
        encoding="utf-8",
    )
    report = {
        "dataset": DATASET.name,
        "base_training_images_once": len(originals),
        "dvids_training_images": len(additions),
        "dvids_repeats": REPEATS,
        "indexed_training_samples": len(indexed),
        "effective_dvids_share": len(additions) * REPEATS / len(indexed),
        "validation_test_policy": "unchanged; oversampling applies to train index only",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
