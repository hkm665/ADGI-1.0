"""Per-update validation-effect diagnostics for parent-readiness counterfactuals.

For each candidate update 254-256, compare the same-prefix apply/skip branches
immediately before and after the update. Record per-example loss, correctness,
and target-logit margin changes alongside gradient/update magnitudes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.native_transformer_parent_update_ablation_multiseed import (
    BATCH_SIZE,
    PARENT_UPDATES,
    WINDOW_UPDATES,
    apply_training_update,
    batch_summary,
    make_model_and_optimizer,
)
from scripts.native_transformer_trained_parent_growth_pilot import (
    VALIDATION_SIZE,
    make_batch,
    make_config,
    state_tree_sha256,
)


def gradient_update_geometry(train_gradients, validation_gradients, parameter_deltas=None) -> dict:
    """Measure pre-update train/validation gradient alignment and update projection."""
    indexed_pairs = [
        (index, train, validation)
        for index, (train, validation) in enumerate(zip(train_gradients, validation_gradients))
        if train is not None and validation is not None
    ]
    pairs = [(train, validation) for _, train, validation in indexed_pairs]
    train_sq = sum(float(train.detach().float().pow(2).sum().item()) for train, _ in pairs)
    validation_sq = sum(float(validation.detach().float().pow(2).sum().item()) for _, validation in pairs)
    dot = sum(float((train.detach().float() * validation.detach().float()).sum().item()) for train, validation in pairs)
    train_norm = train_sq ** 0.5
    validation_norm = validation_sq ** 0.5
    cosine = dot / (train_norm * validation_norm) if train_norm > 0.0 and validation_norm > 0.0 else 0.0
    result = {
        "train_validation_gradient_dot": dot,
        "train_validation_gradient_cosine": cosine,
        "train_gradient_norm_unclipped": train_norm,
        "validation_gradient_norm": validation_norm,
    }
    if parameter_deltas is not None:
        result["first_order_predicted_validation_loss_delta"] = sum(
            float((validation.detach().float() * delta.detach().float()).sum().item())
            for index, _, validation in indexed_pairs
            for delta in (parameter_deltas[index],)
        )
    return result


def virtual_optimizer_update_geometry(model, optimizer, parameters, validation_gradients) -> tuple[dict, list[torch.Tensor]]:
    """Preview the exact optimizer step on cloned model/state without mutating the live branch."""
    import copy

    virtual_model, virtual_optimizer = copy.deepcopy((model, optimizer))
    virtual_parameters = [parameter for parameter in virtual_model.parameters() if parameter.requires_grad]
    if len(virtual_parameters) != len(parameters):
        raise AssertionError("virtual optimizer parameter ordering does not match the live model")
    for live_parameter, virtual_parameter in zip(parameters, virtual_parameters):
        gradient = live_parameter.grad
        virtual_parameter.grad = None if gradient is None else gradient.detach().clone()
    virtual_optimizer.step()
    deltas = [
        virtual_parameter.detach() - live_parameter.detach()
        for live_parameter, virtual_parameter in zip(parameters, virtual_parameters)
    ]
    projection = sum(
        float((validation_gradient.detach().float() * delta.detach().float()).sum().item())
        for validation_gradient, delta in zip(validation_gradients, deltas)
        if validation_gradient is not None
    )
    squared = sum(delta.detach().float().pow(2).sum() for delta in deltas)
    return {
        "virtual_first_order_predicted_validation_loss_delta": projection,
        "virtual_parameter_update_l2": float(torch.sqrt(squared).item()),
    }, deltas


def apply_training_update_with_geometry(model, optimizer, batch, validation) -> dict:
    """Apply one update while measuring its pre-update validation-gradient geometry."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_loss = model(**batch)["loss"]
    if not torch.isfinite(train_loss).item():
        raise FloatingPointError("non-finite loss during update-window counterfactual")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    train_gradients = torch.autograd.grad(train_loss, parameters, allow_unused=True)
    was_training = model.training
    model.eval()
    validation_loss = model(**validation)["loss"]
    if not torch.isfinite(validation_loss).item():
        raise FloatingPointError("non-finite validation loss before candidate update")
    validation_gradients = torch.autograd.grad(validation_loss, parameters, allow_unused=True)
    model.train(was_training)
    for parameter, gradient in zip(parameters, train_gradients):
        parameter.grad = None if gradient is None else gradient.detach().clone()
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    virtual_geometry, virtual_deltas = virtual_optimizer_update_geometry(
        model, optimizer, parameters, validation_gradients
    )
    before = [parameter.detach().clone() for parameter in parameters]
    optimizer.step()
    deltas = [parameter.detach() - previous for parameter, previous in zip(parameters, before)]
    max_virtual_error = max(
        (float((actual - predicted).abs().max().item()) for actual, predicted in zip(deltas, virtual_deltas)),
        default=0.0,
    )
    if max_virtual_error > 1e-7:
        raise AssertionError(
            f"virtual optimizer preview diverged from committed AdamW step: {max_virtual_error}"
        )
    squared = sum(delta.float().pow(2).sum() for delta in deltas)
    result = {
        "train_loss": float(train_loss.item()),
        "gradient_norm_pre_clip": float(gradient_norm.item()),
        "parameter_update_l2": float(torch.sqrt(squared).item()),
        "virtual_optimizer_step_max_abs_error": max_virtual_error,
    }
    result.update(virtual_geometry)
    result.update(gradient_update_geometry(train_gradients, validation_gradients, deltas))
    return result


def per_example_validation_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Return token-averaged per-example CE, accuracy, and target-vs-best-other margin."""
    predictions = logits[:, :-1, :]
    targets = labels[:, 1:].contiguous()
    mask = targets.ne(-100)
    if not torch.all(mask.any(dim=1)):
        raise ValueError("every validation example must contain at least one target")
    safe_targets = targets.clamp_min(0)
    token_losses = F.cross_entropy(
        predictions.contiguous().view(-1, predictions.size(-1)),
        targets.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(targets)
    target_logits = predictions.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    other_logits = predictions.masked_fill(
        F.one_hot(safe_targets, num_classes=predictions.size(-1)).bool(),
        float("-inf"),
    ).amax(dim=-1)
    margins = target_logits - other_logits
    weights = mask.to(token_losses.dtype)
    counts = weights.sum(dim=1)
    per_loss = (token_losses * weights).sum(dim=1) / counts
    per_accuracy = ((predictions.argmax(dim=-1).eq(targets) & mask).to(weights.dtype).sum(dim=1) / counts)
    per_margin = (margins.masked_fill(~mask, 0.0) * weights).sum(dim=1) / counts
    return {
        "per_example_loss": [float(x) for x in per_loss.detach().cpu().tolist()],
        "per_example_accuracy": [float(x) for x in per_accuracy.detach().cpu().tolist()],
        "per_example_margin": [float(x) for x in per_margin.detach().cpu().tolist()],
        "accuracy": float(((predictions.argmax(dim=-1).eq(targets) & mask).sum().item()) / mask.sum().item()),
    }


def validation_snapshot(model, validation: dict[str, torch.Tensor]) -> dict:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(**validation)
        labels = validation["labels"]
        if "attention_mask" in validation:
            labels = labels.masked_fill(~validation["attention_mask"].bool(), -100)
        per_example = per_example_validation_metrics(output["logits"], labels)
        aggregate = {
            "loss": float(output["loss"].item()),
            "accuracy": per_example["accuracy"],
        }
        if "language_model_loss" in output:
            aggregate["language_model_loss"] = float(output["language_model_loss"].item())
        if "moe_aux_loss" in output:
            aggregate["moe_aux_loss"] = float(output["moe_aux_loss"].item())
    model.train(was_training)
    return {"aggregate": aggregate, **per_example}


def snapshot_fingerprint(snapshot: dict) -> str:
    payload = {
        key: snapshot[key]
        for key in ("aggregate", "per_example_loss", "per_example_accuracy", "per_example_margin")
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def attach_validation_effect(step: dict, before: dict, after: dict) -> dict:
    step["validation_before"] = before["aggregate"]
    step["validation_after"] = after["aggregate"]
    step["validation_before_sha256"] = snapshot_fingerprint(before)
    step["validation_after_sha256"] = snapshot_fingerprint(after)
    # Preserve pre-update per-example state as candidate predictive features.
    # These are measured before applying the candidate update, unlike *_delta.
    for key in ("per_example_loss", "per_example_accuracy", "per_example_margin"):
        step[f"{key}_before"] = list(before[key])
        step[f"{key}_after"] = list(after[key])
        step[f"{key}_delta"] = [
            float(a - b) for a, b in zip(after[key], before[key])
        ]
    return step


def run_branch(skip_update, parent_model, parent_optimizer, parent_rng_state, validation, seed):
    import copy

    model, optimizer = copy.deepcopy((parent_model, parent_optimizer))
    torch.set_rng_state(parent_rng_state.clone())
    steps, batches = [], []
    for update in WINDOW_UPDATES:
        batch = make_batch(seed * 10_000 + update, BATCH_SIZE)
        batches.append(batch_summary(batch, update))
        before = validation_snapshot(model, validation)
        if update == skip_update:
            step = {"update": update, "skipped": True}
        else:
            step = {"update": update, "skipped": False, **apply_training_update_with_geometry(model, optimizer, batch, validation)}
        after = validation_snapshot(model, validation)
        attach_validation_effect(step, before, after)
        step["model_state_sha256_after_step"] = state_tree_sha256(model.state_dict())
        step["optimizer_state_sha256_after_step"] = state_tree_sha256(optimizer.state_dict())
        step["batch_sha256"] = batches[-1]["batch_sha256"]
        steps.append(step)
    final_snapshot = validation_snapshot(model, validation)
    return {
        "skip_update": skip_update,
        "steps": steps,
        "batches": batches,
        "final_validation": final_snapshot["aggregate"],
        "final_validation_snapshot_sha256": snapshot_fingerprint(final_snapshot),
        "model_state_sha256": state_tree_sha256(model.state_dict()),
        "optimizer_state_sha256": state_tree_sha256(optimizer.state_dict()),
    }


def run_seed(seed: int) -> dict:
    torch.manual_seed(seed)
    model, optimizer = make_model_and_optimizer()
    validation = make_batch(seed + 900_000, VALIDATION_SIZE)
    for update in range(1, PARENT_UPDATES + 1):
        batch = make_batch(seed * 10_000 + update, BATCH_SIZE)
        apply_training_update(model, optimizer, batch)
    parent_model = model
    parent_optimizer = optimizer
    parent_rng_state = torch.get_rng_state().clone()
    branches = [
        run_branch(None, parent_model, parent_optimizer, parent_rng_state, validation, seed),
        run_branch(None, parent_model, parent_optimizer, parent_rng_state, validation, seed),
        *[
            run_branch(skip, parent_model, parent_optimizer, parent_rng_state, validation, seed)
            for skip in WINDOW_UPDATES
        ],
    ]
    baseline, repeat = branches[:2]
    no_skip_repeat_exact = (
        baseline["model_state_sha256"] == repeat["model_state_sha256"]
        and baseline["optimizer_state_sha256"] == repeat["optimizer_state_sha256"]
        and baseline["final_validation"] == repeat["final_validation"]
        and baseline["final_validation_snapshot_sha256"] == repeat["final_validation_snapshot_sha256"]
        and baseline["steps"] == repeat["steps"]
    )
    prefix_pairs_match = True
    for branch in branches[2:]:
        candidate = branch["skip_update"]
        base_step = next(step for step in baseline["steps"] if step["update"] == candidate)
        skip_step = next(step for step in branch["steps"] if step["update"] == candidate)
        if base_step["validation_before_sha256"] != skip_step["validation_before_sha256"]:
            prefix_pairs_match = False
        if skip_step["validation_before_sha256"] != skip_step["validation_after_sha256"]:
            prefix_pairs_match = False
        branch["skipped_update"] = branch.pop("skip_update")
    return {
        "seed": seed,
        "parent_checkpoint_update": PARENT_UPDATES,
        "window_updates": WINDOW_UPDATES,
        "within_run_no_skip_repeat_exact": no_skip_repeat_exact,
        "candidate_prefix_pairs_match": prefix_pairs_match,
        "baseline_reference": baseline,
        "branches": branches,
        "controls": {
            "architecture": make_config().to_dict(),
            "batch_size": BATCH_SIZE,
            "validation_examples": VALIDATION_SIZE,
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "claim_boundary": (
            "Synthetic arithmetic task. Per-example changes measure immediate held-out "
            "validation effects of one candidate update from a shared prefix; they are "
            "diagnostics, not a validated general update-selection rule."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/parent_update_predictive_diagnostics_8seed.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261241, 20261249)))
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    seeds = [run_seed(seed) for seed in args.seeds]
    payload = {
        "experiment": "eight-seed per-update validation-effect diagnostics",
        "seeds": seeds,
        "all_no_skip_repeats_exact": all(seed["within_run_no_skip_repeat_exact"] for seed in seeds),
        "all_candidate_prefix_pairs_match": all(seed["candidate_prefix_pairs_match"] for seed in seeds),
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": "Synthetic arithmetic task only; no general optimizer rule or language-capability claim.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["all_no_skip_repeats_exact"] or not payload["all_candidate_prefix_pairs_match"]:
        print("ERROR: reproducibility or shared-prefix pairing gate failed.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
