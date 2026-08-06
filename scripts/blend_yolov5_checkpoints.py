"""Interpolate two compatible YOLOv5 deployment checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def deployment_model(checkpoint: dict) -> torch.nn.Module:
    return checkpoint.get("ema") or checkpoint["model"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    base_checkpoint = torch.load(
        args.base, map_location="cpu", weights_only=False
    )
    target_checkpoint = torch.load(
        args.target, map_location="cpu", weights_only=False
    )
    base_model = deployment_model(base_checkpoint).float()
    target_model = deployment_model(target_checkpoint).float()
    base_state = base_model.state_dict()
    target_state = target_model.state_dict()
    if base_state.keys() != target_state.keys():
        raise ValueError("Checkpoint state-dict keys do not match")

    blended_state: dict[str, torch.Tensor] = {}
    for key, base_value in base_state.items():
        target_value = target_state[key]
        if base_value.shape != target_value.shape:
            raise ValueError(f"Shape mismatch for {key}")
        if torch.is_floating_point(base_value):
            blended_state[key] = (
                base_value * (1.0 - args.alpha)
                + target_value * args.alpha
            )
        else:
            blended_state[key] = (
                target_value.clone()
                if args.alpha >= 0.5
                else base_value.clone()
            )

    blended_model = copy.deepcopy(base_model)
    blended_model.load_state_dict(blended_state, strict=True)
    blended_model = blended_model.half()
    output_checkpoint = {
        "epoch": -1,
        "best_fitness": None,
        "model": blended_model,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "opt": None,
        "git": None,
        "date": None,
        "blend": {
            "base": str(args.base.resolve()),
            "target": str(args.target.resolve()),
            "target_alpha": args.alpha,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, args.output)
    metadata = args.output.with_suffix(".json")
    metadata.write_text(
        json.dumps(output_checkpoint["blend"], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output_checkpoint["blend"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
