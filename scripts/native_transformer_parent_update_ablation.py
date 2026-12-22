"""Leave-one-update-out counterfactuals for the seed-20261248 readiness regression.

Replays the original parent pilot through update 253, then forks the exact
model+AdamW+CPU-RNG state. Each branch skips at most one of updates 254, 255, 256.
The no-skip branch must match the original readiness artifact fingerprints.
"""
from __future__ import annotations

import argparse
import collections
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

SEED = 20261248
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
    parent_model_state,
    parent_optimizer_state,
    parent_rng_state: torch.Tensor,
    validation,
):
    model, optimizer = make_model_and_optimizer()
    model.load_state_dict(parent_model_state)
    optimizer.load_state_dict(parent_optimizer_state)
    # Model construction consumes RNG; restore the exact fork RNG state after
    # constructing each branch so stochastic kernels/dropout share one stream.
    torch.set_rng_state(parent_rng_state.clone())
    steps = []
    batches = []
    for update in WINDOW_UPDATES:
        batch = make_batch(SEED * 10_000 + update, BATCH_SIZE)
        batches.append(batch_summary(batch, update))
        if update == skip_update:
            steps.append({"update": update, "skipped": True})
        else:
            steps.append({
                "update": update,
                "skipped": False,
                **apply_training_update(model, optimizer, batch),
            })
    metrics = evaluate_parent(model, validation)
    return {
        "skip_update": skip_update,
        "steps": steps,
        "batches": batches,
        "final_validation": metrics,
        "model_state_sha256": state_tree_sha256(model.state_dict()),
        "optimizer_state_sha256": state_tree_sha256(optimizer.state_dict()),
    }


def run_experiment() -> dict:
    torch.manual_seed(SEED)
    model, optimizer = make_model_and_optimizer()
    validation = make_batch(SEED + 900_000, VALIDATION_SIZE)
    prefix_history = []
    for update in range(1, PARENT_UPDATES + 1):
        batch = make_batch(SEED * 10_000 + update, BATCH_SIZE)
        apply_training_update(model, optimizer, batch)
        if update % 16 == 0:
            prefix_history.append({"update": update, **evaluate_parent(model, validation)})

    parent_model_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    # Optimizer state contains tensors; deepcopy preserves exact AdamW moments.
    import copy
    parent_optimizer_state = copy.deepcopy(optimizer.state_dict())
    parent_rng_state = torch.get_rng_state().clone()
    parent_model_sha256 = state_tree_sha256(parent_model_state)
    parent_optimizer_sha256 = state_tree_sha256(parent_optimizer_state)
    parent_rng_sha256 = hashlib.sha256(bytes(parent_rng_state.tolist())).hexdigest()

    # Two no-skip branches establish an exact within-run reference on this host.
    branches = [
        run_counterfactual(None, parent_model_state, parent_optimizer_state, parent_rng_state, validation),
        run_counterfactual(None, parent_model_state, parent_optimizer_state, parent_rng_state, validation),
        *[
            run_counterfactual(skip, parent_model_state, parent_optimizer_state, parent_rng_state, validation)
            for skip in WINDOW_UPDATES
        ],
    ]
    baseline, no_skip_repeat = branches[:2]
    no_skip_repeat_exact = (
        baseline["model_state_sha256"] == no_skip_repeat["model_state_sha256"]
        and baseline["optimizer_state_sha256"] == no_skip_repeat["optimizer_state_sha256"]
        and baseline["final_validation"] == no_skip_repeat["final_validation"]
    )
    if not no_skip_repeat_exact:
        raise AssertionError(
            "Two no-skip branches from the same update-253 model+optimizer+RNG state were not identical: "
            f"first=({baseline['model_state_sha256']}, {baseline['optimizer_state_sha256']}) "
            f"repeat=({no_skip_repeat['model_state_sha256']}, {no_skip_repeat['optimizer_state_sha256']})"
        )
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
        "experiment": "seed-20261248 within-run leave-one-update-out parent readiness counterfactual",
        "seed": SEED,
        "parent_checkpoint_update": PARENT_UPDATES,
        "window_updates": WINDOW_UPDATES,
        "parent_state_sha256": parent_model_sha256,
        "parent_optimizer_state_sha256": parent_optimizer_sha256,
        "parent_rng_state_sha256": parent_rng_sha256,
        "prefix_validation_history": prefix_history,
        "within_run_no_skip_repeat_exact": no_skip_repeat_exact,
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
            "Synthetic single-operation arithmetic task. Each branch omits exactly one "
            "of the same-seed training recipe updates 254-256 from the same model+optimizer+RNG "
            "state at update 253; no-skip repeatability is checked within this run. "
            "This is a local counterfactual, not a direct replay of a historical runner."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/parent_readiness_update_ablation.json")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    payload = run_experiment()
    payload["elapsed_seconds"] = time.perf_counter() - started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
