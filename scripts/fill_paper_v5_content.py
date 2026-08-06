#!/usr/bin/env python3
"""Fill the reviewed manuscript only from locked result artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "reports" / "paper_v5_work" / "content_draft.md"
METRICS = ROOT / "reports" / "submission_results" / "paper_metrics.json"
FAILURE_DECISIONS = (
    ROOT
    / "reports"
    / "locked_confirmatory_failure_review"
    / "review_decisions.json"
)
OUTPUT = ROOT / "reports" / "paper_v5_work" / "content_final.md"
TOKEN_RE = re.compile(r"\[LOCKED_[A-Z0-9_]+\]")


def f3(value: float) -> str:
    return f"{value:.3f}"


def signed(value: float) -> str:
    return f"{value:+.3f}"


def mean_sd(entry: dict[str, float]) -> str:
    return f'{f3(entry["mean"])} ± {f3(entry["std"])}'


def interval(entry: dict[str, float]) -> str:
    return f'[{signed(entry["ci95_low"])}, {signed(entry["ci95_high"])}]'


def row_map(replacements: dict[str, str], prefix: str, row: dict[str, object]) -> None:
    replacements[f"[LOCKED_{prefix}_P]"] = mean_sd(row["precision"])
    replacements[f"[LOCKED_{prefix}_R]"] = mean_sd(row["recall"])
    replacements[f"[LOCKED_{prefix}_M50]"] = mean_sd(row["map50"])
    replacements[f"[LOCKED_{prefix}_M95]"] = mean_sd(row["map50_95"])
    active = row["per_class"]["active_drowning"]
    replacements[f"[LOCKED_{prefix}_ACTIVE_AP50]"] = mean_sd(active["ap50"])
    replacements[f"[LOCKED_{prefix}_ACTIVE_R25]"] = mean_sd(
        active["recall_at_conf_0_25"]
    )


def gate_reason(gates: dict[str, bool]) -> str:
    labels = {
        "overall_map50_delta_ge_0_020": "the +0.020 mAP@0.5 threshold",
        "overall_map50_95_delta_ge_0_010": "the +0.010 mAP@0.5:0.95 threshold",
        "active_ap50_non_regression": "active-drowning AP@0.5 non-regression",
        "active_recall_0_25_non_regression": "active-drowning recall@0.25 non-regression",
        "map50_positive_in_at_least_2_of_3_seeds": "positive mAP@0.5 direction in at least two seeds",
    }
    failed = [labels[name] for name, passed in gates.items() if not passed]
    if not failed:
        return "all numerical and direction requirements were satisfied"
    if len(failed) == 1:
        return f"it missed {failed[0]}"
    return "it missed " + ", ".join(failed[:-1]) + f", and {failed[-1]}"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("final manuscript content already exists; do not overwrite")
    required = (DRAFT, METRICS, FAILURE_DECISIONS)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    failure = json.loads(FAILURE_DECISIONS.read_text(encoding="utf-8"))
    if failure.get("status") != "VISUALLY_REVIEWED":
        raise RuntimeError("failure-case visual review is not complete")
    aggregate = metrics["aggregate"]
    delta = metrics["delta_proposed_minus_baseline"]
    bootstrap = metrics["bootstrap"]["delta_proposed_minus_baseline"]
    gates = metrics["gates"]
    gate_pass = bool(metrics["all_performance_gates_pass"])
    replacements: dict[str, str] = {}

    for method, prefix in (
        ("yolov5n", "N"),
        ("baseline", "B"),
        ("figshare", "V5"),
        ("multisource", "V6"),
        ("proposed", "MIX"),
    ):
        row_map(replacements, prefix, aggregate[method])

    replacements.update(
        {
            "[LOCKED_PROPOSED_MAP50_MEAN]": f3(aggregate["proposed"]["map50"]["mean"]),
            "[LOCKED_PROPOSED_MAP50_SD]": f3(aggregate["proposed"]["map50"]["std"]),
            "[LOCKED_PROPOSED_MAP5095_MEAN]": f3(
                aggregate["proposed"]["map50_95"]["mean"]
            ),
            "[LOCKED_PROPOSED_MAP5095_SD]": f3(
                aggregate["proposed"]["map50_95"]["std"]
            ),
            "[LOCKED_BASELINE_MAP50_MEAN]": f3(aggregate["baseline"]["map50"]["mean"]),
            "[LOCKED_BASELINE_MAP50_SD]": f3(aggregate["baseline"]["map50"]["std"]),
            "[LOCKED_BASELINE_MAP5095_MEAN]": f3(
                aggregate["baseline"]["map50_95"]["mean"]
            ),
            "[LOCKED_BASELINE_MAP5095_SD]": f3(
                aggregate["baseline"]["map50_95"]["std"]
            ),
            "[LOCKED_DELTA_MAP50]": signed(delta["map50"]),
            "[LOCKED_DELTA_MAP5095]": signed(delta["map50_95"]),
            "[LOCKED_DELTA_ACTIVE_AP50]": signed(delta["active_drowning_ap50"]),
            "[LOCKED_DELTA_ACTIVE_R25]": signed(
                delta["active_recall_at_conf_0_25"]
            ),
            "[LOCKED_CI_MAP50]": interval(bootstrap["map50"]),
            "[LOCKED_CI_MAP5095]": interval(bootstrap["map50_95"]),
            "[LOCKED_CI_ACTIVE_AP50]": interval(bootstrap["active_ap50"]),
            "[LOCKED_CI_ACTIVE_R25]": interval(
                bootstrap["active_recall_at_conf_0_25"]
            ),
            "[LOCKED_GATE_PASS_FAIL]": "passed" if gate_pass else "did not pass",
            "[LOCKED_GATE_REASON]": gate_reason(gates),
            "[LOCKED_GATE_INTERPRETATION]": (
                "met the complete predeclared performance gate"
                if gate_pass
                else "did not meet the complete predeclared performance gate"
            ),
            "[LOCKED_HARDWARE]": str(metrics["hardware"]),
        }
    )

    for class_name, short in (
        ("active_drowning", "AC"),
        ("passive_drowning", "PC"),
        ("swimming", "SC"),
    ):
        reference = aggregate["baseline"]["per_class"][class_name]
        proposed = aggregate["proposed"]["per_class"][class_name]
        replacements[f"[LOCKED_B_{short}50]"] = mean_sd(reference["ap50"])
        replacements[f"[LOCKED_B_{short}95]"] = mean_sd(reference["ap50_95"])
        replacements[f"[LOCKED_M_{short}50]"] = mean_sd(proposed["ap50"])
        replacements[f"[LOCKED_M_{short}95]"] = mean_sd(proposed["ap50_95"])
        replacements[f"[LOCKED_D_{short}50]"] = signed(
            delta[f"{class_name}_ap50"]
        )
        replacements[f"[LOCKED_D_{short}95]"] = signed(
            delta[f"{class_name}_ap50_95"]
        )

    for method, prefix in (("yolov5n", "N"), ("baseline", "S"), ("proposed", "M")):
        efficiency = metrics["efficiency"][method]
        parameters = efficiency["parameters"]
        gflops = efficiency["gflops"]
        replacements[f"[LOCKED_{prefix}_PARAMS]"] = (
            f"{int(parameters):,}" if parameters is not None else "not reported"
        )
        replacements[f"[LOCKED_{prefix}_GFLOPS]"] = (
            f"{float(gflops):.1f}" if gflops is not None else "not reported"
        )
        replacements[f"[LOCKED_{prefix}_SIZE]"] = mean_sd(efficiency["size_mb"])
        replacements[f"[LOCKED_{prefix}_PRE]"] = mean_sd(efficiency["preprocess_ms"])
        replacements[f"[LOCKED_{prefix}_INF]"] = mean_sd(efficiency["inference_ms"])
        replacements[f"[LOCKED_{prefix}_NMS]"] = mean_sd(efficiency["nms_ms"])
        replacements[f"[LOCKED_{prefix}_FPS]"] = mean_sd(efficiency["end_to_end_fps"])

    stage_delta = {
        method: aggregate[method]["map50"]["mean"] - aggregate["baseline"]["map50"]["mean"]
        for method in ("figshare", "multisource", "proposed")
    }
    replacements["[LOCKED_COMPONENT_INTERPRETATION]"] = (
        f'On the frozen set, Figshare adaptation changed mAP@0.5 by {signed(stage_delta["figshare"])}, '
        f'multi-source adaptation by {signed(stage_delta["multisource"])}, and the final interpolation by '
        f'{signed(stage_delta["proposed"])} relative to the matched reference. Interpolation changed '
        f'mAP@0.5 by {signed(aggregate["proposed"]["map50"]["mean"] - aggregate["multisource"]["map50"]["mean"])} '
        "relative to the directly adapted model, exposing whether reference-domain retention also transferred to the independent sources."
    )
    class_deltas = {
        class_name: delta[f"{class_name}_ap50"] for class_name in (
            "active_drowning",
            "passive_drowning",
            "swimming",
        )
    }
    ordered = sorted(class_deltas.items(), key=lambda item: item[1], reverse=True)
    replacements["[LOCKED_PER_CLASS_INTERPRETATION]"] = (
        "The AP@0.5 changes were "
        + ", ".join(f"{name.replace('_', ' ')} {signed(value)}" for name, value in ordered)
        + ". These class estimates remain conditional on the observed videos, particularly the single active-drowning source session."
    )
    replacements["[LOCKED_FAILURE_SUMMARY]"] = str(failure["paper_summary"])

    primary_sentence = (
        f'The proposed model changed frozen-set mAP@0.5 by {signed(delta["map50"])} and '
        f'mAP@0.5:0.95 by {signed(delta["map50_95"])} relative to the matched reference. '
    )
    if gate_pass:
        discussion = primary_sentence + "All predeclared numerical, class-safety, and seed-direction requirements were met."
        conclusion = (
            primary_sentence
            + "The complete predeclared confirmatory gate was met under the target-centred four-video evaluation."
        )
    else:
        discussion = primary_sentence + f'The complete gate was not met because {gate_reason(gates)}.'
        conclusion = (
            primary_sentence
            + "The complete predeclared gate was not met; the work is therefore presented as an auditable data-and-evaluation study rather than a confirmed detector-performance advance."
        )
    replacements["[LOCKED_DISCUSSION_OPENING]"] = discussion
    replacements["[LOCKED_CONCLUSION_RESULT]"] = conclusion

    raw = DRAFT.read_text(encoding="utf-8")
    raw = re.sub(
        r"^Status: working manuscript text\..*?evidence\.\n\n",
        "",
        raw,
        count=1,
        flags=re.DOTALL,
    )
    for token, value in replacements.items():
        raw = raw.replace(token, value)
    unresolved = sorted(set(TOKEN_RE.findall(raw)))
    if unresolved:
        raise RuntimeError(f"unresolved manuscript tokens: {unresolved}")
    OUTPUT.write_text(raw, encoding="utf-8")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

