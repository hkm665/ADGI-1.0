"""Repeatability audit for the five-seed LCSI gradient-path experiment.

Runs each frozen seed/arm twice under a constrained deterministic CPU setup.
This measures same-seed run-to-run reproducibility; it is not a new
performance-confirmation experiment and does not alter model or optimizer code.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import torch

import scripts.context_44_symbol_lcsi_record_gradient_ablation as experiment


def _repeat_signature(row: dict) -> tuple:
    summary = row["heldout"]
    return (
        row["initial_model_sha256"],
        row["initial_reader_sha256"],
        row["schedule_step_sha256"],
        row["final_model_sha256"],
        row["final_reader_sha256"],
        row["loss_first_20"],
        row["loss_last_20"],
        summary["address_score_matrix_sha256"],
        summary["address_top1_accuracy"],
        summary["positive_global_margin_count"],
        summary["minimum_global_margin"],
        summary["positive_same_lhs_margin_count"],
        summary["minimum_same_lhs_slot_margin"],
    )


def run(repeats: int = 2, steps: int = 600, seeds=None) -> dict:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")

    # Explicit, conservative CPU determinism settings. These are isolated to
    # this audit process and do not change the canonical experiment workflow.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
        torch.backends.mkldnn.deterministic = True

    selected_seeds = tuple(experiment.SEEDS if seeds is None else seeds)
    rows = []
    comparisons = []
    for seed in selected_seeds:
        data = experiment.build_seed_data(seed)
        schedule, schedule_hashes = experiment.build_schedule(seed, steps)
        for arm in experiment.ENCODER_MODES:
            arm_rows = []
            for repeat in range(repeats):
                (model, reader, _), training = experiment._train_one(
                    seed, arm, schedule, schedule_hashes
                )
                heldout = experiment._evaluate(
                    model,
                    reader,
                    experiment.HELDOUT_KEYS,
                    experiment.ALL_KEYS,
                    [data["rhs_map"][key] for key in experiment.ALL_KEYS],
                    data["rhs_map"],
                    data,
                    arm,
                )
                row = {
                    "seed": seed,
                    "arm": arm,
                    "repeat": repeat,
                    "initial_model_sha256": training["initial_model_sha256"],
                    "initial_reader_sha256": training["initial_reader_sha256"],
                    "schedule_step_sha256": experiment._sha(training["schedule_step_sha256"]),
                    "final_model_sha256": experiment._module_digest(model),
                    "final_reader_sha256": experiment._module_digest(reader),
                    "loss_first_20": training["loss_first_20"],
                    "loss_last_20": training["loss_last_20"],
                    "heldout": {
                        "address_score_matrix_sha256": heldout["summary"]["address_score_matrix_sha256"],
                        "address_top1_accuracy": heldout["summary"]["address_top1_accuracy"],
                        "positive_global_margin_count": heldout["summary"]["positive_global_margin_count"],
                        "minimum_global_margin": heldout["summary"]["minimum_global_margin"],
                        "positive_same_lhs_margin_count": heldout["summary"]["positive_same_lhs_margin_count"],
                        "minimum_same_lhs_slot_margin": heldout["summary"]["minimum_same_lhs_slot_margin"],
                    },
                }
                rows.append(row)
                arm_rows.append(row)

            signatures = [_repeat_signature(row) for row in arm_rows]
            exact_match = all(signature == signatures[0] for signature in signatures[1:])
            comparisons.append({
                "seed": seed,
                "arm": arm,
                "repeat_count": repeats,
                "exact_repeat_match": exact_match,
                "distinct_signature_count": len(set(signatures)),
                "final_model_hashes": [row["final_model_sha256"] for row in arm_rows],
                "final_reader_hashes": [row["final_reader_sha256"] for row in arm_rows],
                "loss_last_20": [row["loss_last_20"] for row in arm_rows],
                "heldout_accuracy": [row["heldout"]["address_top1_accuracy"] for row in arm_rows],
                "minimum_global_margin": [row["heldout"]["minimum_global_margin"] for row in arm_rows],
            })

    return {
        "experiment": "lcsi_same_seed_determinism_audit",
        "scope": "same-process repeated training under deterministic CPU settings",
        "steps": steps,
        "repeats": repeats,
        "seeds": list(selected_seeds),
        "arms": list(experiment.ENCODER_MODES),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_num_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled) if hasattr(torch.backends, "mkldnn") else None,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        },
        "all_repeats_exact": all(row["exact_repeat_match"] for row in comparisons),
        "comparisons": comparisons,
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(repeats=args.repeats, steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print(json.dumps({
        "all_repeats_exact": result["all_repeats_exact"],
        "comparisons": len(result["comparisons"]),
        "runs": len(result["runs"]),
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
