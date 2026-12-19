"""Same-seed repeatability audit for the LCSI gradient-path experiment.

Runs the identical five-seed, three-arm experiment twice in one process under
strict PyTorch deterministic settings and compares final model/reader hashes,
training losses, audit hashes and held-out predictions.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
from pathlib import Path

import torch

from scripts.context_44_symbol_lcsi_record_gradient_ablation import (
    ENCODER_MODES,
    SEEDS,
    _sha,
    run,
)


def configure_determinism() -> dict:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    random.seed(0)
    return {
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": (
            bool(torch.backends.mkldnn.enabled)
            if hasattr(torch.backends, "mkldnn") else None
        ),
        "mkldnn_deterministic": (
            bool(torch.backends.mkldnn.deterministic)
            if hasattr(torch.backends, "mkldnn") else None
        ),
        "cudnn_benchmark": (
            bool(torch.backends.cudnn.benchmark)
            if hasattr(torch.backends, "cudnn") else None
        ),
        "float32_matmul_precision": (
            torch.get_float32_matmul_precision()
            if hasattr(torch, "get_float32_matmul_precision") else None
        ),
        "torch_config": torch.__config__.show(),
    }


def _signatures(result: dict) -> dict:
    signatures = {}
    for seed_row in result["per_seed"]:
        for arm in seed_row["arms"]:
            training = arm["training"]
            key = f'{seed_row["seed"]}:{arm["encoder_mode"]}'
            payload = {
                "initial_model_sha256": training["initial_model_sha256"],
                "initial_reader_sha256": training["initial_reader_sha256"],
                "final_model_sha256": training["final_model_sha256"],
                "final_reader_sha256": training["final_reader_sha256"],
                "schedule_step_sha256": training["schedule_step_sha256"],
                "per_step_train_only_audit_sha256": training[
                    "per_step_train_only_audit_sha256"
                ],
                "loss_first_20": training["loss_first_20"],
                "loss_last_20": training["loss_last_20"],
                "heldout_rows_sha256": _sha(arm["heldout"]["rows"]),
                "seen_rows_sha256": _sha(arm["seen"]["rows"]),
                "integrity_gates": arm["integrity_gates"],
                "performance_metrics": arm["performance_metrics"],
            }
            signatures[key] = {
                "signature_sha256": _sha(payload),
                "fields": payload,
            }
    return signatures


def run_repeatability(steps: int = 600, repeats: int = 2) -> dict:
    if repeats < 2:
        raise ValueError("repeatability audit requires at least two identical runs")
    environment = configure_determinism()
    run_results = []
    signatures = []
    for repeat_index in range(repeats):
        random.seed(0)
        torch.manual_seed(0)
        result = run(steps=steps, seeds=SEEDS, include_negative_control=True)
        run_results.append({
            "repeat_index": repeat_index,
            "acceptance_gates": result["acceptance_gates"],
            "failed_acceptance_gates": result["failed_acceptance_gates"],
            "performance_summary": result["performance_summary"],
        })
        signatures.append(_signatures(result))

    reference = signatures[0]
    comparison_rows = []
    for key in sorted(reference):
        row = {"seed_arm": key, "repeat_signatures": []}
        reference_fields = reference[key]["fields"]
        for repeat_index, current in enumerate(signatures):
            item = current[key]
            changed_fields = [
                field for field in reference_fields
                if item["fields"][field] != reference_fields[field]
            ]
            row["repeat_signatures"].append({
                "repeat_index": repeat_index,
                "signature_sha256": item["signature_sha256"],
                "changed_fields_vs_repeat_0": changed_fields,
            })
        row["exactly_equal_across_repeats"] = all(
            item["signature_sha256"] == reference[key]["signature_sha256"]
            for item in row["repeat_signatures"]
        )
        comparison_rows.append(row)

    repeatability_pass = all(
        row["exactly_equal_across_repeats"] for row in comparison_rows
    )
    integrity_pass = all(
        not item["failed_acceptance_gates"] for item in run_results
    )
    gates = {
        "strict_deterministic_settings_active": (
            environment["deterministic_algorithms"]
            and environment["torch_num_threads"] == 1
            and environment["torch_num_interop_threads"] == 1
        ),
        "all_integrity_gates_pass_every_repeat": integrity_pass,
        "same_seed_arm_training_and_prediction_signatures_identical": repeatability_pass,
    }
    return {
        "schema_version": 1,
        "experiment": "lcsi_gradient_path_same_seed_repeatability",
        "claim_scope": (
            "same-process/same-runner deterministic repeatability diagnostic for the "
            "one-layer 32-dimensional synthetic 44-symbol LCSI mechanism experiment; "
            "not cross-platform bitwise reproducibility or natural-language capability"
        ),
        "protocol": {
            "seeds": list(SEEDS),
            "arms": list(ENCODER_MODES),
            "steps_per_arm_per_repeat": steps,
            "repeat_count": repeats,
            "negative_control_enabled": True,
            "compare_fields": [
                "initial/final model and reader hashes",
                "per-step schedule and train-only audit hashes",
                "first/last loss windows",
                "held-out and seen prediction rows",
                "integrity and performance gates",
            ],
        },
        "environment": environment,
        "runs": run_results,
        "per_seed_arm_comparisons": comparison_rows,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_repeatability(steps=args.steps, repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "acceptance_gates": result["acceptance_gates"],
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "repeat_count": args.repeats,
        "seed_arm_count": len(result["per_seed_arm_comparisons"]),
    }, sort_keys=True))
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
