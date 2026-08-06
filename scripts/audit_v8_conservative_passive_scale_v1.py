"""Audit passive-drowning target scale in the conservative physical train pool.

Only unique physical training units from conservative view A are read.  The
fixed validation, test, external, and locked splits are not accessed.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = (
    ROOT / "reports" / "drowning_v8_conservative_ab_views" / "A" / "provenance.csv"
)
REPORT = ROOT / "reports" / "drowning_v8_conservative_passive_scale_audit_v2"


def scale_bin(area: float) -> str:
    if area < 0.005:
        return "tiny_lt_0.5pct"
    if area < 0.02:
        return "small_0.5_to_2pct"
    if area < 0.08:
        return "medium_2_to_8pct"
    if area < 0.20:
        return "large_8_to_20pct"
    return "xlarge_ge_20pct"


def quantile(values: list[float], fraction: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing existing report: {REPORT}")
    REPORT.mkdir(parents=True)

    physical: dict[str, dict[str, str]] = {}
    with PROVENANCE.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            physical.setdefault(row["unit_id"], row)

    instances: list[dict[str, object]] = []
    passive_images: set[str] = set()
    source_group_images: dict[str, set[str]] = defaultdict(set)
    for unit_id, row in sorted(physical.items()):
        # Materialized labels contain the conservative view's audited semantic
        # remapping.  Raw source labels are not interchangeable (notably for
        # Figshare publisher classes), so scale auditing must read this path.
        label = Path(row["materialized_label"])
        if not label.is_file():
            raise FileNotFoundError(label)
        passive_index = 0
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"Malformed YOLO label in {label}: {line}")
            class_id = int(float(parts[0]))
            if class_id != 1:
                continue
            x, y, width, height = map(float, parts[1:5])
            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < width <= 1
                and 0 < height <= 1
            ):
                raise ValueError(f"Invalid normalized box in {label}: {line}")
            area = width * height
            passive_index += 1
            passive_images.add(unit_id)
            source_group_images[row["source_group"]].add(unit_id)
            instances.append(
                {
                    "unit_id": unit_id,
                    "passive_index": passive_index,
                    "origin_kind": row["origin_kind"],
                    "source_group": row["source_group"],
                    "production_group": row["production_group"],
                    "source_image": row["source_image"],
                    "source_label": row["source_label"],
                    "semantic_materialized_label": row["materialized_label"],
                    "x_center_norm": x,
                    "y_center_norm": y,
                    "width_norm": width,
                    "height_norm": height,
                    "area_fraction": area,
                    "area_percent": area * 100,
                    "scale_bin": scale_bin(area),
                }
            )

    with (REPORT / "passive_instances.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(instances[0]))
        writer.writeheader()
        writer.writerows(instances)

    areas = [float(row["area_fraction"]) for row in instances]
    bin_instances = Counter(str(row["scale_bin"]) for row in instances)
    bin_images: dict[str, set[str]] = defaultdict(set)
    group_instances: dict[str, Counter[str]] = defaultdict(Counter)
    for row in instances:
        bin_images[str(row["scale_bin"])].add(str(row["unit_id"]))
        group_instances[str(row["source_group"])][str(row["scale_bin"])] += 1
    ordered_bins = [
        "tiny_lt_0.5pct",
        "small_0.5_to_2pct",
        "medium_2_to_8pct",
        "large_8_to_20pct",
        "xlarge_ge_20pct",
    ]
    summary = {
        "status": "CONSERVATIVE_PHYSICAL_TRAIN_PASSIVE_SCALE_AUDIT_COMPLETE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "unique physical units in conservative view A train only",
        "physical_train_images": len(physical),
        "passive_images": len(passive_images),
        "passive_instances": len(instances),
        "area_fraction_quantiles": {
            "minimum": min(areas),
            "q10": quantile(areas, 0.10),
            "q25": quantile(areas, 0.25),
            "median": quantile(areas, 0.50),
            "q75": quantile(areas, 0.75),
            "q90": quantile(areas, 0.90),
            "maximum": max(areas),
        },
        "instances_by_scale_bin": {
            name: bin_instances.get(name, 0) for name in ordered_bins
        },
        "images_by_scale_bin_nonexclusive": {
            name: len(bin_images.get(name, set())) for name in ordered_bins
        },
        "medium_2_to_8pct": {
            "instances": bin_instances.get("medium_2_to_8pct", 0),
            "images": len(bin_images.get("medium_2_to_8pct", set())),
            "share_of_passive_instances": bin_instances.get("medium_2_to_8pct", 0)
            / len(instances),
        },
        "instances_by_source_group_and_scale": {
            group: {name: counts.get(name, 0) for name in ordered_bins}
            for group, counts in sorted(group_instances.items())
        },
        "passive_images_by_source_group": {
            group: len(images) for group, images in sorted(source_group_images.items())
        },
        "protected_splits_accessed": False,
        "training_data_modified": False,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
