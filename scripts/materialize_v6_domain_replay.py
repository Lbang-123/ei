"""Materialize a true path-level replay set for YOLOv5.

YOLOv5 de-duplicates repeated entries in a text image index. This builder uses
hard-linked aliases so every replay occurrence has a distinct path without
duplicating the underlying image bytes on NTFS.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def link_or_copy(source: Path, destination: Path) -> str:
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-repeats", type=int, default=3)
    parser.add_argument("--figshare-repeats", type=int, default=1)
    parser.add_argument("--wang-repeats", type=int, default=1)
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")

    image_output = output / "images" / "train"
    label_output = output / "labels" / "train"
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    source_images = sorted(
        path
        for path in (dataset / "images" / "train").iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    groups = {
        "base": [
            path
            for path in source_images
            if not path.name.startswith(("figshare_", "wang2628_"))
        ],
        "figshare": [
            path for path in source_images if path.name.startswith("figshare_")
        ],
        "wang": [
            path for path in source_images if path.name.startswith("wang2628_")
        ],
    }
    repeats = {
        "base": args.base_repeats,
        "figshare": args.figshare_repeats,
        "wang": args.wang_repeats,
    }
    short = {"base": "b", "figshare": "f", "wang": "w"}
    link_modes: Counter[str] = Counter()
    manifest_rows: list[str] = [
        "alias_image,source_image,group,replay_index,image_mode,label_mode"
    ]
    alias_count = 0
    for group_name in ("base", "figshare", "wang"):
        for replay_index in range(repeats[group_name]):
            for source_index, source_image in enumerate(groups[group_name]):
                source_label = (
                    dataset / "labels" / "train" / f"{source_image.stem}.txt"
                )
                if not source_label.is_file():
                    raise FileNotFoundError(source_label)
                alias_stem = (
                    f"{short[group_name]}{replay_index}_{source_index:06d}"
                )
                alias_image = image_output / f"{alias_stem}{source_image.suffix.lower()}"
                alias_label = label_output / f"{alias_stem}.txt"
                image_mode = link_or_copy(source_image, alias_image)
                label_mode = link_or_copy(source_label, alias_label)
                link_modes.update((f"image_{image_mode}", f"label_{label_mode}"))
                manifest_rows.append(
                    ",".join(
                        (
                            alias_image.as_posix(),
                            source_image.as_posix(),
                            group_name,
                            str(replay_index),
                            image_mode,
                            label_mode,
                        )
                    )
                )
                alias_count += 1

    (output / "manifest.csv").write_text(
        "\n".join(manifest_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "source_dataset": str(dataset),
        "output": str(output),
        "physical_unique_train_images": len(source_images),
        "groups": {
            name: {"images": len(paths), "repeats": repeats[name]}
            for name, paths in groups.items()
        },
        "effective_train_paths": alias_count,
        "storage_modes": dict(link_modes),
        "note": (
            "Aliases are intentional domain-replay weights, not additional "
            "unique dataset images."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
