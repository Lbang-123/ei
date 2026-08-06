"""Select replay aliases from a materialized domain-replay dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument(
        "--prefixes",
        nargs="+",
        default=["b0_", "b1_", "f0_", "w0_"],
    )
    args = parser.parse_args()

    images = sorted(
        path.resolve()
        for path in args.images.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.name.startswith(tuple(args.prefixes))
    )
    counts: Counter[str] = Counter()
    for path in images:
        prefix = next(prefix for prefix in args.prefixes if path.name.startswith(prefix))
        counts[prefix] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(path.as_posix() for path in images) + "\n",
        encoding="utf-8",
    )
    summary = {
        "source": str(args.images.resolve()),
        "prefix_counts": dict(counts),
        "effective_train_paths": len(images),
        "index": str(args.output.resolve()),
    }
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
