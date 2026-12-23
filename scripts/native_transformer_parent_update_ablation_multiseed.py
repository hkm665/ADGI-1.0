"""Multi-seed leave-one-update-out counterfactuals for readiness-window updates.

Replays the original parent pilot through update 253, then forks the exact
model+AdamW+CPU-RNG state. Each branch skips at most one of updates 254, 255, 256.
The no-skip branch must match the original readiness artifact fingerprints.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from scripts.native_transformer_trained_parent_growth_pilot import (
    BATCH_SIZE,
    LEARNING_RATE,
    OPERATIONS,
    VALIDATION_SIZE,
    evaluate_parent,
    make_batch,
    make_config,
    state_tree_sha256,
)
from adgi.native_transformer import build_model

PARENT_UPDATES = 253
WINDOW_UPDATES = (254, 255, 256)


def batch_summary(batch: dict[str, torch.Tensor], update: int) -> dict:
    inputs = batch["input_ids"].detach().cpu().contiguous()
    labels = batch["labels"].detach().cpu().contiguous()
    operation_counts = collections.Counter(int(x) for x in inputs[:, 0].tolist())
    target_counts = collections.Counter(int(x) for x in labels.reshape(-1).tolist() if int(x) >= 0)
    rows = [tuple(int(v) for v in row) for row in inputs.tolist()]
    digest = hashlib.sha256(
        bytes(inputs.reshape(-1).view(torch.uint8).tolist()) + bytes(labels.reshape(-1).view(torch.uint8).tolist())
    ).hexdigest()
    return {
        "update": update,
        "batch_size": int(inputs.shape[0]),
        "operation_counts": {str(k): operation_counts.get(k, 0) for k in sorted(OPERATIONS)},
        "target_counts": {str(k): target_counts[k] for k in sorted(target_counts)},
        "value_below_24": int((inputs[:, 1] < 24).sum().item()),
        "value_at_least_24": int((inputs[:, 1] >= 24).sum().item()),
        "unique_rows": len(set(rows)),
        "batch_sha256": digest,
    }


def apply_training_update(model, optimizer, batch) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch)["loss"]
    if not torch.isfinite(loss).item():
        raise FloatingPointError("non-finite loss during update-window counterfactual")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.step()
    squared = sum(
        (parameter.detach() - previous).float().pow(2).sum()
        for parameter, previous in zip(model.parameters(), before)
    )
    return {
        "train_loss": float(loss.item()),
        "gradient_norm_pre_clip": float(gradient_norm.item()),
        "parameter_update_l2": float(torch.sqrt(squared).item()),
    }


def make_model_and_optimizer():
    model = build_model(make_config())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0,
        foreach=False, fused=False,
    )
    return model, optimizer


def run_counterfactual(
    skip_update: int | None,
    parent_model,
    parent_optimizer,
    parent_rng_state: torch.Tensor,
    validation,
    seed: int,
):
    # Deep-copy model and optimizer together to preserve parameter references.
    model, optimizer = copy.deepcopy((parent_model, parent_optimizer))
    model_parameter_ids = {id(parameter) for parameter in model.parameters()}
    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if not optimizer_parameter_ids.issubset(model_parameter_ids):
        raise AssertionError("deep-copied optimizer is not bound to the copied model")
    torch.set_rng_state(parent_rng_state.clone())
    steps, batches = [], []
    for update in WINDOW_UPDATES:
        batch = make_batch(seed * 10_000 + update, BATCH_SIZE)
        batches.append(batch_summary(batch, update))
        if update == skip_update:
            step = {"update": update, "skipped": True}
        else:
            step = {"update": update, "skipped": False, **apply_training_update(model, optimizer, batch)}
        step["model_state_sha256_after_step"] = state_tree_sha256(model.state_dict())
        step["optimizer_state_sha256_after_step"] = state_tree_sha256(optimizer.state_dict())
        step["batch_sha256"] = batches[-1]["batch_sha256"]
        steps.append(step)
    metrics = evaluate_parent(model, validation)
    return {
        "skip_update": skip_update,
        "steps": steps,
        "batches": batches,
        "final_validation": metrics,
        "model_state_sha256": state_tree_sha256(model.state_dict()),
        "optimizer_state_sha256": state_tree_sha256(optimizer.state_dict()),
    }

def run_experiment(seed: int) -> dict:
    torch.manual_seed(seed)
    model, optimizer = make_model_and_optimizer()
    validation = make_batch(seed + 900_000, VALIDATION_SIZE)
    prefix_history = []
    for update in range(1, PARENT_UPDATES + 1):
        batch = make_batch(seed * 10_000 + update, BATCH_SIZE)
        apply_training_update(model, optimizer, batch)
        if update % 16 == 0:
            prefix_history.append({"update": update, **evaluate_parent(model, validation)})

    parent_model = model
    parent_optimizer = optimizer
    parent_rng_state = torch.get_rng_state().clone()
    parent_model_sha256 = state_tree_sha256(parent_model.state_dict())
    parent_optimizer_sha256 = state_tree_sha256(parent_optimizer.state_dict())
    parent_rng_sha256 = hashlib.sha256(bytes(parent_rng_state.tolist())).hexdigest()

    # Two no-skip branches establish an exact within-run reference on this host.
    branches = [
        run_counterfactual(None, parent_model, parent_optimizer, parent_rng_state, validation, seed),
        run_counterfactual(None, parent_model, parent_optimizer, parent_rng_state, validation, seed),
        *[
            run_counterfactual(skip, parent_model, parent_optimizer, parent_rng_state, validation, seed)
            for skip in WINDOW_UPDATES
        ],
    ]
    baseline, no_skip_repeat = branches[:2]
    no_skip_repeat_exact = (
        baseline["model_state_sha256"] == no_skip_repeat["model_state_sha256"]
        and baseline["optimizer_state_sha256"] == no_skip_repeat["optimizer_state_sha256"]
        and baseline["final_validation"] == no_skip_repeat["final_validation"]
    )
    first_mismatch_update = None
    if not no_skip_repeat_exact:
        for first_step, repeat_step in zip(baseline["steps"], no_skip_repeat["steps"]):
            if (
                first_step["model_state_sha256_after_step"] != repeat_step["model_state_sha256_after_step"]
                or first_step["optimizer_state_sha256_after_step"] != repeat_step["optimizer_state_sha256_after_step"]
                or first_step["batch_sha256"] != repeat_step["batch_sha256"]
            ):
                first_mismatch_update = first_step["update"]
                break
    for branch in branches[2:]:
        branch["skipped_update"] = branch.pop("skip_update")
    baseline_acc = baseline["final_validation"]["accuracy"]
    baseline_loss = baseline["final_validation"]["loss"]
    for branch in branches[2:]:
        branch["delta_vs_no_skip"] = {
            "accuracy": branch["final_validation"]["accuracy"] - baseline_acc,
            "loss": branch["final_validation"]["loss"] - baseline_loss,
        }
    return {
        "experiment": "multi-seed within-run leave-one-update-out parent readiness counterfactual",
        "seed": seed,
        "parent_checkpoint_update": PARENT_UPDATES,
        "window_updates": WINDOW_UPDATES,
        "parent_state_sha256": parent_model_sha256,
        "parent_optimizer_state_sha256": parent_optimizer_sha256,
        "parent_rng_state_sha256": parent_rng_sha256,
        "prefix_validation_history": prefix_history,
        "within_run_no_skip_repeat_exact": no_skip_repeat_exact,
        "within_run_first_mismatch_update": first_mismatch_update,
        "baseline_reference": baseline,
        "branches": branches,
        "controls": {
            "architecture": make_config().to_dict(),
            "batch_size": BATCH_SIZE,
            "validation_examples": VALIDATION_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "optimizer": "AdamW(foreach=False,fused=False)",
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "claim_boundary": (
            "Synthetic single-operation arithmetic task. Each seed has paired branches; each branch omits exactly one "
            "of the same-seed training recipe updates 254-256 from the same model+optimizer+RNG "
            "state at update 253; no-skip repeatability is checked within this run. "
            "This is a local counterfactual, not a direct replay of a historical runner."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/parent_readiness_update_ablation_multiseed.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261245, 20261248])
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    results = [run_experiment(seed) for seed in args.seeds]
    payload = {"experiment": "multi-seed leave-one-update-out counterfactual", "seeds": results, "all_within_run_no_skip_repeats_exact": all(item["within_run_no_skip_repeat_exact"] for item in results), "claim_boundary": "Synthetic arithmetic task; per-seed local counterfactuals only. Not a general optimizer rule or language-capability result."}
    payload["elapsed_seconds"] = time.perf_counter() - started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["all_within_run_no_skip_repeats_exact"]:
        print("ERROR: no-skip branches diverged; skip effects are not interpretable.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
