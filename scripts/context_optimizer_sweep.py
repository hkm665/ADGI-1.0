"""Development-only learning-rate sensitivity sweep for synthetic context tasks.

Uses development seeds disjoint from the five-seed acceptance set. This script
does not change acceptance thresholds or select a model from acceptance seeds.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from scripts import context_conditioning_experiment as conditioning
from scripts import context_compositional_experiment as composition

DEV_SEEDS = (101, 202, 303)
LEARNING_RATES = (0.003, 0.006, 0.012)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--output", default="artifacts/context_optimizer_sweep.json")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False

    rows = []
    for learning_rate in LEARNING_RATES:
        for seed in DEV_SEEDS:
            # The conditioning experiment trainer returns an intervention-result
            # mapping (not a model); preserve its native deterministic evaluation.
            content_results = conditioning.train(
                "content_only", seed, learning_rate=learning_rate, steps=args.steps)
            content_clean = content_results["clean"]
            robust_results = conditioning.train(
                "robust_combined", seed, learning_rate=learning_rate, steps=args.steps)
            robust_checks = {
                name: robust_results[name]
                for name in (
                    "clean", "content_swap", "channel_swap", "both_swap",
                    "neutral_content", "neutral_channel",
                )
            }
            composition_model = composition.train(
                "combined", seed, learning_rate=learning_rate, steps=args.steps)
            composition_checks = {
                name: composition.evaluate(composition_model, "combined", seed + 101, name)
                for name in ("clean", "content_swap", "channel_swap", "both_swap")
            }
            rows.append({
                "seed": seed,
                "learning_rate": learning_rate,
                "steps": args.steps,
                "conditioning_content_only": content_clean,
                "conditioning_robust_combined": robust_checks,
                "orthogonal_composition": composition_checks,
            })

    summary = []
    for rate in LEARNING_RATES:
        selected = [row for row in rows if row["learning_rate"] == rate]
        summary.append({
            "learning_rate": rate,
            "conditioning_content_only_mean_accuracy": statistics.mean(
                row["conditioning_content_only"]["accuracy"] for row in selected),
            "conditioning_content_only_min_accuracy": min(
                row["conditioning_content_only"]["accuracy"] for row in selected),
            "composition_clean_min_accuracy": min(
                row["orthogonal_composition"]["clean"]["accuracy"] for row in selected),
            "composition_counterfactual_min_accuracy": min(
                row["orthogonal_composition"][name]["accuracy"]
                for row in selected for name in ("content_swap", "channel_swap", "both_swap")),
            "robust_combined_content_swap_min_accuracy": min(
                row["conditioning_robust_combined"]["content_swap"]["accuracy"] for row in selected),
            "robust_combined_channel_swap_min_accuracy": min(
                row["conditioning_robust_combined"]["channel_swap"]["accuracy"] for row in selected),
            "robust_combined_neutral_content_min_accuracy": min(
                row["conditioning_robust_combined"]["neutral_content"]["accuracy"] for row in selected),
            "robust_combined_neutral_channel_min_accuracy": min(
                row["conditioning_robust_combined"]["neutral_channel"]["accuracy"] for row in selected),
        })
    report = {
        "schema_version": "adgi-context-optimizer-sweep-v1",
        "evaluation_type": "development_only_hyperparameter_diagnostic",
        "development_seeds": list(DEV_SEEDS),
        "acceptance_seeds": list(conditioning.SEEDS),
        "learning_rates": list(LEARNING_RATES),
        "steps_per_fit": args.steps,
        "mkldnn_enabled": torch.backends.mkldnn.enabled if hasattr(torch.backends, "mkldnn") else None,
        "rows": rows,
        "summary": summary,
        "interpretation": (
            "Diagnostic only. Development seeds are disjoint from acceptance seeds. "
            "No acceptance threshold is changed and no acceptance result is inferred."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "output": str(output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
