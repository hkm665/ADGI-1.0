"""Paired Stage-A timing ablation for 48->49 Transformer growth.

Compares 1, 4, and 8 output-projection-only updates before unfreezing the
new block's upstream projections. Every arm shares the same initialization,
precomputed batches, total update count, optimizer settings, and validation set.
This remains a synthetic algorithmic experiment, not a language benchmark.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import sys
import time
from math import sqrt
from dataclasses import replace
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, TransformerBlock, build_model
from scripts.native_transformer_growth_rule_generalization import (
    LEARNING_RATE,
    OPERATIONS,
    SEEDS,
    TRAIN_BATCH_SIZE,
    TRAIN_STEPS as DEFAULT_TRAIN_STEPS,
    VALIDATION_BATCH_SIZE,
    WEIGHT_DECAY,
    evaluate,
    make_config,
    make_rule_batch,
    train_step,
)

STAGE_A_SCHEDULES = (1, 4, 8)
UPSTREAM_NAMES = (
    "attention.q_proj.weight",
    "attention.k_proj.weight",
    "attention.v_proj.weight",
    "feed_forward.gate_proj.weight",
    "feed_forward.up_proj.weight",
)


def make_stage_a_optimizer(parameters) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False,
        fused=False,
    )


def configure_reproducible_cpu() -> dict[str, object]:
    """Apply and report deterministic CPU execution controls before model work."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    return {
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def parameter_update(before: torch.Tensor, after: torch.Tensor) -> dict[str, float]:
    delta = (after.detach() - before).norm()
    before_norm = before.norm()
    relative_defined = float(before_norm.item()) > 1e-12
    return {
        "parameter_norm_before": float(before_norm.item()),
        "parameter_norm_after": float(after.detach().norm().item()),
        "update_l2": float(delta.item()),
        "relative_update": float((delta / before_norm).item()) if relative_defined else None,
        "relative_update_defined": relative_defined,
    }


def evaluate_new_block_contribution(
    model: torch.nn.Module,
    block: TransformerBlock,
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Measure the trained block's causal contribution by bypassing both residual branches.

    Zeroing attention.o_proj and feed_forward.down_proj makes this inserted
    block an identity map while leaving every parent parameter untouched.
    We restore the trained weights before returning.
    """
    attention_weight = block.attention.o_proj.weight.detach().clone()
    down_weight = block.feed_forward.down_proj.weight.detach().clone()
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            full = model(batch["input_ids"], labels=batch["labels"])
            full_logits = full["logits"].detach().clone()
            full_loss = float(full["loss"].item())
            targets = batch["labels"][:, 1:]
            mask = targets.ne(-100)
            full_accuracy = float(
                (full_logits[:, :-1, :].argmax(dim=-1).eq(targets) & mask).sum().item()
                / mask.sum().item()
            )

            block.attention.o_proj.weight.zero_()
            block.feed_forward.down_proj.weight.zero_()
            bypassed = model(batch["input_ids"], labels=batch["labels"])
            bypass_logits = bypassed["logits"]
            bypass_loss = float(bypassed["loss"].item())
            bypass_accuracy = float(
                (bypass_logits[:, :-1, :].argmax(dim=-1).eq(targets) & mask).sum().item()
                / mask.sum().item()
            )
            logit_delta = full_logits - bypass_logits
            return {
                "full_validation_loss": full_loss,
                "bypassed_validation_loss": bypass_loss,
                "loss_improvement_from_new_block": bypass_loss - full_loss,
                "full_validation_accuracy": full_accuracy,
                "bypassed_validation_accuracy": bypass_accuracy,
                "accuracy_improvement_from_new_block": full_accuracy - bypass_accuracy,
                "logit_delta_rms": float(logit_delta.square().mean().sqrt().item()),
                "logit_delta_max_abs": float(logit_delta.abs().max().item()),
            }
    finally:
        with torch.no_grad():
            block.attention.o_proj.weight.copy_(attention_weight)
            block.feed_forward.down_proj.weight.copy_(down_weight)
        model.train(was_training)


def set_parent_parameter_trainability(
    child: torch.nn.Module,
    block: TransformerBlock,
    trainable: bool,
) -> list[torch.nn.Parameter]:
    """Set requires_grad on the preserved parent, never on the inserted block."""
    block_ids = {id(parameter) for parameter in block.parameters()}
    parent_parameters = [parameter for parameter in child.parameters() if id(parameter) not in block_ids]
    for parameter in parent_parameters:
        parameter.requires_grad_(trainable)
    return parent_parameters


def stage_a_optimizer_parameters(
    child: torch.nn.Module,
    stage_b_parameters: list[torch.nn.Parameter],
) -> list[torch.nn.Parameter]:
    """Train the preserved parent and new output projections during Stage A."""
    stage_b_ids = {id(parameter) for parameter in stage_b_parameters}
    return [
        parameter for parameter in child.parameters()
        if parameter.requires_grad and id(parameter) not in stage_b_ids
    ]


def clip_optimizer_gradients(
    optimizer: torch.optim.Optimizer,
    max_norm: float = 1.0,
) -> float:
    """Apply one global norm clip to every optimizer parameter with a gradient."""
    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.grad is not None
    ]
    if not parameters:
        return 0.0
    total_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    return float(total_norm.item())


def validate_total_updates(total_updates: int) -> int:
    if total_updates < max(STAGE_A_SCHEDULES) + 1:
        raise ValueError("total_updates must leave at least one Stage B update after every Stage A schedule")
    return total_updates


def interval(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.mean(values)
    stdev = statistics.stdev(values)
    standard_error = stdev / sqrt(len(values))
    critical = 2.364624  # two-sided 95% Student-t, df=7
    return mean, stdev, mean - critical * standard_error, mean + critical * standard_error


def build_candidate(initial_state: dict[str, torch.Tensor], config: NativeTransformerConfig):
    child = build_model(config)
    child.load_state_dict(initial_state, strict=True)
    child.config = replace(config, n_layers=49)
    block = TransformerBlock(child.config)
    torch.nn.init.zeros_(block.attention.o_proj.weight)
    torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
    child.layers.insert(24, block)
    if child.config.n_layers != len(child.layers) or len(child.layers) != 49:
        raise AssertionError("candidate config and actual depth must both equal 49")
    return child, block


def run_schedule(
    seed: int,
    config: NativeTransformerConfig,
    initial_state: dict[str, torch.Tensor],
    train_batches: list[dict[str, torch.Tensor]],
    validation_batch: dict[str, torch.Tensor],
    stage_a_steps: int,
    block_init_rng_state: torch.Tensor,
    total_updates: int,
    parent_trainable: bool = True,
) -> dict:
    if stage_a_steps not in STAGE_A_SCHEDULES:
        raise ValueError(f"unsupported Stage A schedule: {stage_a_steps}")
    torch.set_rng_state(block_init_rng_state.clone())
    child, block = build_candidate(initial_state, config)
    output_parameters = [block.attention.o_proj.weight, block.feed_forward.down_proj.weight]
    output_names = ("attention_o", "ffn_down")
    output_ids = {id(parameter) for parameter in output_parameters}
    upstream_parameters = [parameter for parameter in block.parameters() if id(parameter) not in output_ids]
    named = dict(block.named_parameters())

    for parameter in upstream_parameters:
        parameter.requires_grad_(False)
    parent_parameters = [parameter for parameter in child.parameters() if id(parameter) not in {id(p) for p in block.parameters()}]
    parent_initial_parameters = [(parameter, parameter.detach().clone()) for parameter in parent_parameters]
    set_parent_parameter_trainability(child, block, parent_trainable)
    stage_a_parameters = stage_a_optimizer_parameters(child, upstream_parameters)
    if not all(id(parameter) in {id(p) for p in stage_a_parameters} for parameter in output_parameters):
        raise AssertionError("both new output projections must be trainable in Stage A")
    if parent_trainable and not all(id(parameter) in {id(p) for p in stage_a_parameters} for parameter in parent_parameters):
        raise AssertionError("all preserved parent parameters must remain trainable in Stage A")
    if not parent_trainable and any(id(parameter) in {id(p) for p in stage_a_parameters} for parameter in parent_parameters):
        raise AssertionError("parent parameters must be excluded from the frozen-parent optimizer")
    optimizer = make_stage_a_optimizer(stage_a_parameters)

    stage_a_trace = []
    stage_b_trace = []
    train_losses = []
    for step in range(stage_a_steps):
        before = {name: parameter.detach().clone() for name, parameter in zip(output_names, output_parameters)}
        optimizer.zero_grad(set_to_none=True)
        loss = child(**train_batches[step])["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite Stage A loss")
        loss.backward()
        grad_norms = {
            name: float(parameter.grad.norm().item())
            for name, parameter in zip(output_names, output_parameters)
        }
        if not all(parameter.grad is None for parameter in upstream_parameters):
            raise AssertionError("Stage A upstream gradients must remain None")
        gradient_norm_before_clip = clip_optimizer_gradients(optimizer, 1.0)
        optimizer.step()
        updates = {
            name: parameter_update(before[name], parameter)
            for name, parameter in zip(output_names, output_parameters)
        }
        stage_a_trace.append({
            "step": step + 1,
            "train_loss": float(loss.detach().item()),
            "output_projection_gradient_norms": grad_norms,
            "output_projection_updates": updates,
            "upstream_gradients_all_none": True,
            "optimizer_gradient_norm_before_clip": gradient_norm_before_clip,
        })
        train_losses.append(float(loss.detach().item()))

    for parameter in upstream_parameters:
        parameter.requires_grad_(True)
    optimizer.add_param_group({"params": upstream_parameters})

    for step in range(stage_a_steps, total_updates):
        before = {name: named[name].detach().clone() for name in UPSTREAM_NAMES}
        optimizer.zero_grad(set_to_none=True)
        loss = child(**train_batches[step])["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite Stage B loss")
        loss.backward()
        grad_norms = {name: float(named[name].grad.norm().item()) for name in UPSTREAM_NAMES}
        if not all(value > 0.0 for value in grad_norms.values()):
            raise AssertionError("all Stage B Q/K/V/gate/up gradients must be nonzero")
        gradient_norm_before_clip = clip_optimizer_gradients(optimizer, 1.0)
        optimizer.step()
        updates = {
            name: parameter_update(before[name], named[name])
            for name in UPSTREAM_NAMES
        }
        stage_b_trace.append({
            "step": step + 1,
            "train_loss": float(loss.detach().item()),
            "upstream_gradient_norms": grad_norms,
            "upstream_parameter_updates": updates,
            "optimizer_gradient_norm_before_clip": gradient_norm_before_clip,
        })
        train_losses.append(float(loss.detach().item()))

    validation_loss, validation_accuracy = evaluate(child, validation_batch)
    new_block_contribution = evaluate_new_block_contribution(child, block, validation_batch)
    parent_delta_sq = sum(
        float((parameter.detach() - initial).square().sum().item())
        for parameter, initial in parent_initial_parameters
    )
    parent_initial_sq = sum(float(initial.square().sum().item()) for _, initial in parent_initial_parameters)
    result = {
        "seed": seed,
        "parent_trainable": parent_trainable,
        "parent_parameter_update_l2": parent_delta_sq ** 0.5,
        "parent_parameter_relative_update": (parent_delta_sq / parent_initial_sq) ** 0.5 if parent_initial_sq > 0 else None,
        "stage_a_steps": stage_a_steps,
        "stage_b_steps": total_updates - stage_a_steps,
        "stage_a_optimizer_parameter_count": sum(parameter.numel() for parameter in stage_a_parameters),
        "stage_a_trace": stage_a_trace,
        "stage_b_trace": stage_b_trace,
        "mean_train_loss": statistics.mean(train_losses),
        "final_validation_loss": validation_loss,
        "final_validation_accuracy": validation_accuracy,
        "new_block_contribution": new_block_contribution,
        "parameter_count": sum(p.numel() for p in child.parameters()),
        "new_block_parameter_count": sum(p.numel() for p in block.parameters()),
    }
    del optimizer, child, block
    gc.collect()
    return result


def run_baseline(
    seed: int,
    config: NativeTransformerConfig,
    initial_state: dict[str, torch.Tensor],
    train_batches: list[dict[str, torch.Tensor]],
    validation_batch: dict[str, torch.Tensor],
    total_updates: int,
) -> dict:
    model = build_model(config)
    model.load_state_dict(initial_state, strict=True)
    optimizer = make_stage_a_optimizer(model.parameters())
    losses = [train_step(model, optimizer, batch) for batch in train_batches]
    validation_loss, validation_accuracy = evaluate(model, validation_batch)
    result = {
        "seed": seed,
        "updates": total_updates,
        "mean_train_loss": statistics.mean(losses),
        "final_validation_loss": validation_loss,
        "final_validation_accuracy": validation_accuracy,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    del optimizer, model
    gc.collect()
    return result


def run_seed(seed: int, config: NativeTransformerConfig, total_updates: int) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed + 700_000)
    train_batches = [
        make_rule_batch(rng, TRAIN_BATCH_SIZE, range(16, 24))
        for _ in range(total_updates)
    ]
    validation_batch = make_rule_batch(
        random.Random(seed + 900_000), VALIDATION_BATCH_SIZE, range(24, 32)
    )
    initial_model = build_model(config)
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in initial_model.state_dict().items()
    }
    initial_loss, initial_accuracy = evaluate(initial_model, validation_batch)
    with torch.no_grad():
        reference_logits = initial_model(train_batches[0]["input_ids"])["logits"].detach().clone()

    baseline = run_baseline(seed, config, initial_state, train_batches, validation_batch, total_updates)
    block_init_rng_state = torch.random.get_rng_state().clone()
    arms = {}
    for stage_a_steps in STAGE_A_SCHEDULES:
        arm = run_schedule(
            seed, config, initial_state, train_batches, validation_batch, stage_a_steps, block_init_rng_state, total_updates
        )
        torch.set_rng_state(block_init_rng_state.clone())
        check_model, _ = build_candidate(initial_state, config)
        with torch.no_grad():
            candidate_logits = check_model(train_batches[0]["input_ids"])["logits"]
        if not torch.equal(reference_logits, candidate_logits):
            raise AssertionError("all schedules must begin with bitwise-identical logits")
        del check_model, candidate_logits
        arm["initial_validation_loss"] = initial_loss
        arm["initial_validation_accuracy"] = initial_accuracy
        arm["initial_logits_bitwise_equal"] = True
        arms[str(stage_a_steps)] = arm

    # Matched causal control: same seed, initialization, batches, optimizer,
    # update budget and Stage-A schedule, but freeze all 48 parent layers.
    frozen_parent_arm = run_schedule(
        seed, config, initial_state, train_batches, validation_batch, 1,
        block_init_rng_state, total_updates, parent_trainable=False,
    )
    torch.set_rng_state(block_init_rng_state.clone())
    frozen_check, _ = build_candidate(initial_state, config)
    with torch.no_grad():
        frozen_logits = frozen_check(train_batches[0]["input_ids"])["logits"]
    if not torch.equal(reference_logits, frozen_logits):
        raise AssertionError("frozen-parent arm must begin with bitwise-identical logits")
    del frozen_check, frozen_logits
    frozen_parent_arm["initial_validation_loss"] = initial_loss
    frozen_parent_arm["initial_validation_accuracy"] = initial_accuracy
    frozen_parent_arm["initial_logits_bitwise_equal"] = True

    del initial_model, reference_logits
    gc.collect()
    return {
        "seed": seed,
        "baseline_48_layer": baseline,
        "arms": arms,
        "parent_frozen_stage_a_1": frozen_parent_arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-updates", type=int, default=DEFAULT_TRAIN_STEPS)
    parser.add_argument("--output", default="artifacts/native_transformer_growth_stage_a_timing.json")
    args = parser.parse_args()
    total_updates = validate_total_updates(args.total_updates)

    execution_environment = configure_reproducible_cpu()
    started = time.perf_counter()
    config = make_config()
    rows = []
    for index, seed in enumerate(SEEDS, start=1):
        seed_started = time.perf_counter()
        print(
            f"[progress] starting seed {index}/{len(SEEDS)} (seed={seed}, total_updates={total_updates})",
            flush=True,
        )
        rows.append(run_seed(seed, config, total_updates))
        print(
            f"[progress] completed seed {index}/{len(SEEDS)} (seed={seed}, "
            f"elapsed_seconds={time.perf_counter() - seed_started:.1f})",
            flush=True,
        )
    aggregate = {}
    for schedule in STAGE_A_SCHEDULES:
        key = str(schedule)
        losses = [row["arms"][key]["final_validation_loss"] for row in rows]
        accuracies = [row["arms"][key]["final_validation_accuracy"] for row in rows]
        aggregate[key] = {
            "stage_a_steps": schedule,
            "stage_b_steps": total_updates - schedule,
            "mean_final_validation_loss": statistics.mean(losses),
            "mean_final_validation_accuracy": statistics.mean(accuracies),
            "losses": losses,
            "accuracies": accuracies,
        }
    new_block_contribution_aggregate = {}
    for schedule in STAGE_A_SCHEDULES:
        contributions = [
            row["arms"][str(schedule)]["new_block_contribution"]
            for row in rows
        ]
        loss_values = [item["loss_improvement_from_new_block"] for item in contributions]
        accuracy_values = [item["accuracy_improvement_from_new_block"] for item in contributions]
        lm, ls, ll, lh = interval(loss_values)
        am, ass, al, ah = interval(accuracy_values)
        new_block_contribution_aggregate[str(schedule)] = {
            "mean_loss_improvement_from_new_block": lm,
            "loss_improvement_95_percent_t_interval": [ll, lh],
            "mean_accuracy_improvement_from_new_block": am,
            "accuracy_improvement_95_percent_t_interval": [al, ah],
            "mean_logit_delta_rms": statistics.mean(
                item["logit_delta_rms"] for item in contributions
            ),
        }

    frozen_contributions = [row["parent_frozen_stage_a_1"]["new_block_contribution"] for row in rows]
    frozen_loss_values = [item["loss_improvement_from_new_block"] for item in frozen_contributions]
    frozen_accuracy_values = [item["accuracy_improvement_from_new_block"] for item in frozen_contributions]
    flm, fls, fll, flh = interval(frozen_loss_values)
    fam, fas, fal, fah = interval(frozen_accuracy_values)
    parent_frozen_aggregate = {
        "stage_a_steps": 1,
        "total_updates": total_updates,
        "mean_loss_improvement_from_new_block": flm,
        "loss_improvement_95_percent_t_interval": [fll, flh],
        "mean_accuracy_improvement_from_new_block": fam,
        "accuracy_improvement_95_percent_t_interval": [fal, fah],
        "mean_logit_delta_rms": statistics.mean(item["logit_delta_rms"] for item in frozen_contributions),
        "mean_parent_parameter_update_l2": statistics.mean(row["parent_frozen_stage_a_1"]["parent_parameter_update_l2"] for row in rows),
        "all_parent_parameters_frozen": all(row["parent_frozen_stage_a_1"]["parent_parameter_update_l2"] == 0.0 for row in rows),
    }

    comparisons = {}
    for schedule in STAGE_A_SCHEDULES:
        loss_diff = [
            row["arms"][str(schedule)]["final_validation_loss"]
            - row["baseline_48_layer"]["final_validation_loss"] for row in rows
        ]
        acc_diff = [
            row["arms"][str(schedule)]["final_validation_accuracy"]
            - row["baseline_48_layer"]["final_validation_accuracy"] for row in rows
        ]
        lm, ls, ll, lh = interval(loss_diff)
        am, ass, al, ah = interval(acc_diff)
        comparisons[f"stage_a_{schedule}_vs_baseline_48"] = {
            "difference_definition": f"49-layer Stage A-{schedule} minus 48-layer baseline",
            "loss_difference_mean": lm,
            "loss_difference_stdev": ls,
            "loss_difference_95_percent_t_interval": [ll, lh],
            "accuracy_difference_mean": am,
            "accuracy_difference_stdev": ass,
            "accuracy_difference_95_percent_t_interval": [al, ah],
        }
    for left, right in ((1, 4), (1, 8), (4, 8)):
        loss_diff = [
            row["arms"][str(right)]["final_validation_loss"]
            - row["arms"][str(left)]["final_validation_loss"] for row in rows
        ]
        acc_diff = [
            row["arms"][str(right)]["final_validation_accuracy"]
            - row["arms"][str(left)]["final_validation_accuracy"] for row in rows
        ]
        lm, ls, ll, lh = interval(loss_diff)
        am, ass, al, ah = interval(acc_diff)
        comparisons[f"{left}_vs_{right}"] = {
            "difference_definition": f"StageA-{right} minus StageA-{left}",
            "loss_difference_mean": lm,
            "loss_difference_stdev": ls,
            "loss_difference_95_percent_t_interval": [ll, lh],
            "accuracy_difference_mean": am,
            "accuracy_difference_stdev": ass,
            "accuracy_difference_95_percent_t_interval": [al, ah],
        }

    payload = {
        "experiment": "paired Stage A timing ablation for 48-to-49 Transformer growth",
        "task": "conditional modular transitions; synthetic algorithmic task only",
        "controls": {
            "seeds": list(SEEDS),
            "stage_a_schedules": list(STAGE_A_SCHEDULES),
            "total_updates_per_arm": total_updates,
            "training_sequences_per_update": TRAIN_BATCH_SIZE,
            "validation_sequences": VALIDATION_BATCH_SIZE,
            "same_precomputed_batches_per_seed": True,
            "same_initialization_per_seed": True,
            "initial_logits_bitwise_equal": True,
            "optimizer": "AdamW",
            "execution_environment": execution_environment,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "insertion_position": 24,
            "model_width": {"d_model": 256, "d_ff": 704, "layers_parent": 48, "layers_candidate": 49},
            "flops_note": "All arms use equal update and token budgets; all grown arms compute 49 layers, so Stage A schedule is the only intended treatment.",
            "stage_a_trainability": "In the primary arms, all 48 preserved parent layers plus the two new output projections are optimized; only the new block upstream parameters are frozen until Stage B.",
            "parent_frozen_control": "An additional Stage-A-1 matched arm freezes all 48 parent layers for the entire run and trains only the inserted block; it shares seed, initial state, precomputed batches, optimizer hyperparameters, validation batch, and total updates with the joint-training Stage-A-1 arm.",
            "gradient_clipping": "Global norm 1.0 across every optimizer parameter with a non-None gradient in both Stage A and Stage B; Stage A includes all preserved parent parameters plus the new output projections.",
        },
        "baseline_48_layer_aggregate": {
            "mean_final_validation_loss": statistics.mean(
                row["baseline_48_layer"]["final_validation_loss"] for row in rows
            ),
            "mean_final_validation_accuracy": statistics.mean(
                row["baseline_48_layer"]["final_validation_accuracy"] for row in rows
            ),
        },
        "aggregate": aggregate,
        "paired_comparisons": comparisons,
        "new_block_contribution_aggregate": new_block_contribution_aggregate,
        "parent_frozen_stage_a_1_aggregate": parent_frozen_aggregate,
        "per_seed": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "decision_boundary": (
            "This ablation estimates the effect of Stage A duration on a synthetic "
            "conditional-rule task. It does not establish language capability, old-task "
            "retention, continual-learning safety, or production readiness."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
