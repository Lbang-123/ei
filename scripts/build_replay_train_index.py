"""Build a deterministic domain-replay training index for a YOLO dataset."""

from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--target-prefix", required=True)
    parser.add_argument("--base-repeats", type=int, default=2)
    parser.add_argument("--target-repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_dir = args.dataset.resolve() / "images" / "train"
    images = sorted(
        path
        for path in train_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    base = [path for path in images if not path.name.startswith(args.target_prefix)]
    target = [path for path in images if path.name.startswith(args.target_prefix)]
    index = base * args.base_repeats + target * args.target_repeats
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(path.as_posix() for path in index) + "\n", encoding="utf-8"
    )
    print(
        f"base={len(base)} x{args.base_repeats}, "
        f"target={len(target)} x{args.target_repeats}, total={len(index)}"
    )


if __name__ == "__main__":
    main()
