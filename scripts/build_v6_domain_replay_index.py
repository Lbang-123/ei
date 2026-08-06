"""Build the domain-balanced replay index used for the v6 fine-tune.

The original-domain images are replayed more often to reduce catastrophic
forgetting, while every Figshare and Wang source image remains represented.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--base-repeats", type=int, default=3)
    parser.add_argument("--figshare-repeats", type=int, default=1)
    parser.add_argument("--wang-repeats", type=int, default=1)
    args = parser.parse_args()

    train_dir = args.dataset.resolve() / "images" / "train"
    images = sorted(
        path
        for path in train_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    figshare = [path for path in images if path.name.startswith("figshare_")]
    wang = [path for path in images if path.name.startswith("wang2628_")]
    base = [
        path
        for path in images
        if not path.name.startswith(("figshare_", "wang2628_"))
    ]

    index = (
        base * args.base_repeats
        + figshare * args.figshare_repeats
        + wang * args.wang_repeats
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(path.as_posix() for path in index) + "\n", encoding="utf-8"
    )

    summary = {
        "dataset": str(args.dataset.resolve()),
        "physical_train_images": len(images),
        "groups": {
            "base": {"images": len(base), "repeats": args.base_repeats},
            "figshare": {
                "images": len(figshare),
                "repeats": args.figshare_repeats,
            },
            "wang": {"images": len(wang), "repeats": args.wang_repeats},
        },
        "effective_epoch_samples": len(index),
        "policy": (
            "Replay the original domain three times while retaining every "
            "Figshare and Wang image once per epoch."
        ),
        "index": str(args.output.resolve()),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
