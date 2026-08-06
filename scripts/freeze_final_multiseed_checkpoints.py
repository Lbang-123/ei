#!/usr/bin/env python3
"""Freeze the six declared checkpoints before confirmatory inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "locked_confirmatory_evaluation" / "checkpoint_freeze.json"
TEST_FREEZE = ROOT / "reports" / "locked_confirmatory_target_v1" / "freeze_manifest.json"
TRAIN_STATUS = ROOT / "reports" / "final_multiseed_training" / "status.txt"
YOLOV5N_STATUS = ROOT / "reports" / "final_yolov5n_training" / "status.txt"
CHECKPOINTS = {
    "yolov5n_seed0": ROOT
    / "runs/final_yolov5n_v3_baseline_100e/yolov5n_default_seed0/weights/best.pt",
    "yolov5n_seed1": ROOT
    / "runs/final_yolov5n_v3_baseline_100e/yolov5n_default_seed1/weights/best.pt",
    "yolov5n_seed2": ROOT
    / "runs/final_yolov5n_v3_baseline_100e/yolov5n_default_seed2/weights/best.pt",
    "baseline_seed0": ROOT
    / "runs/data_expansion_wang_quality_v3_100e/yolov5s_default_seed0/weights/best.pt",
    "baseline_seed1": ROOT
    / "runs/final_multiseed_v3_baseline_100e/yolov5s_default_seed1/weights/best.pt",
    "baseline_seed2": ROOT
    / "runs/final_multiseed_v3_baseline_100e/yolov5s_default_seed2/weights/best.pt",
    "figshare_seed0": ROOT
    / "runs/figshare_underwater_v5_replay_x2_20e/yolov5s_from_v3_seed0/weights/best.pt",
    "figshare_seed1": ROOT
    / "runs/final_multiseed_v5_20e/yolov5s_from_v3_seed1/weights/best.pt",
    "figshare_seed2": ROOT
    / "runs/final_multiseed_v5_20e/yolov5s_from_v3_seed2/weights/best.pt",
    "multisource_seed0": ROOT
    / "runs/drowning_v6_domain_replay_true_x2_10e_stream_w2/yolov5s_from_v5_seed0/weights/best.pt",
    "multisource_seed1": ROOT
    / "runs/final_multiseed_v6_10e/yolov5s_from_v5_seed1/weights/best.pt",
    "multisource_seed2": ROOT
    / "runs/final_multiseed_v6_10e/yolov5s_from_v5_seed2/weights/best.pt",
    "proposed_seed0": ROOT / "runs/drowning_v6_final/weights/balanced_alpha_0.35.pt",
    "proposed_seed1": ROOT
    / "runs/drowning_v6_final/weights/balanced_alpha_0.35_seed1.pt",
    "proposed_seed2": ROOT
    / "runs/drowning_v6_final/weights/balanced_alpha_0.35_seed2.pt",
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest().upper()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("checkpoint freeze already exists; do not overwrite")
    if not TRAIN_STATUS.is_file() or "ALL REQUESTED SEEDS COMPLETE" not in TRAIN_STATUS.read_text(
        encoding="utf-8-sig"
    ):
        raise RuntimeError("multi-seed training has not completed")
    if not YOLOV5N_STATUS.is_file() or "ALL YOLOV5N SEEDS COMPLETE" not in YOLOV5N_STATUS.read_text(
        encoding="utf-8-sig"
    ):
        raise RuntimeError("YOLOv5n baseline training has not completed")
    missing = [str(path) for path in CHECKPOINTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    test_payload = json.loads(TEST_FREEZE.read_text(encoding="utf-8"))
    entries = {}
    for name, path in CHECKPOINTS.items():
        entries[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": digest(path),
            "size_bytes": path.stat().st_size,
        }
    payload = {
        "status": "FROZEN_BEFORE_CONFIRMATORY_INFERENCE",
        "frozen_on": "2026-07-26",
        "confirmatory_artifact": "drowning_locked_confirmatory_target_v1",
        "confirmatory_master_sha256": test_payload["master_sha256"],
        "checkpoints": entries,
        "inference": {
            "image_size": 640,
            "batch_size": 16,
            "confidence_threshold": 0.001,
            "nms_iou": 0.60,
            "task": "test",
            "device": "NVIDIA GeForce RTX 4060 Laptop GPU",
        },
        "selection_rule": (
            "all fifteen declared lightweight baseline, stronger baseline, two intermediate "
            "ablation, and proposed checkpoints "
            "are evaluated once; no confirmatory feedback tuning"
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
