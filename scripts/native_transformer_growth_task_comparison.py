"""Three-seed toy-task comparison: continue 48 layers vs staged 48->49 growth.

This fixed synthetic next-token task tests whether a newly inserted layer can
contribute during training while preserving the initial 48-layer function.
It is exploratory evidence, not a general language-capability benchmark.
"""
from __future__ import annotations

import gc
import json
import platform
import resource
import statistics
from math import sqrt
import time
from dataclasses import replace
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, TransformerBlock, build_model


SEEDS = tuple(range(20261222, 20261232))
TRAIN_STEPS = 32
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01


def peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def make_batch(starts: list[int]) -> dict[str, torch.Tensor]:
    rows = [
        [4 + ((start + offset) % 16) for offset in range(8)]
        for start in starts
    ]
    tokens = torch.tensor(rows, dtype=torch.long)
    return {"input_ids": tokens, "labels": tokens}


def evaluate(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> float:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        value = float(model(**batch)["loss"].item())
    model.train(was_training)
    return value


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch)["loss"]
    if not torch.isfinite(loss).item():
        raise FloatingPointError("non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None],
        1.0,
    )
    optimizer.step()
    return float(loss.detach().item())


def make_config() -> NativeTransformerConfig:
    config = NativeTransformerConfig.adgi_48l_profile(
        vocab_size=64,
        d_model=256,
        n_heads=8,
        n_kv_heads=4,
        d_ff=704,
        max_seq_len=8,
        max_position_embeddings=32,
        dropout=0.0,
        ffn_type="swiglu",
    )
    config.validate()
    return config


def run_seed(seed: int, config: NativeTransformerConfig, train_batch, validation_batch) -> dict:
    torch.manual_seed(seed)
    started = time.perf_counter()

    initial_model = build_model(config)
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in initial_model.state_dict().items()
    }
    initial_validation_loss = evaluate(initial_model, validation_batch)
    with torch.no_grad():
        initial_logits = initial_model(train_batch["input_ids"])["logits"].detach().clone()

    # 48-layer baseline: ordinary full-model continuation.
    baseline = initial_model
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    baseline_train_losses = [
        train_step(baseline, baseline_optimizer, train_batch)
        for _ in range(TRAIN_STEPS)
    ]
    baseline_validation_loss = evaluate(baseline, validation_batch)
    baseline_parameters = sum(p.numel() for p in baseline.parameters())
    del baseline_optimizer, baseline, initial_model
    gc.collect()

    # Rebuild the exact shared initialization and insert a zero-output block.
    child = build_model(config)
    child.load_state_dict(initial_state, strict=True)
    child.config = replace(config, n_layers=49)
    new_block = TransformerBlock(child.config)
    torch.nn.init.zeros_(new_block.attention.o_proj.weight)
    torch.nn.init.zeros_(new_block.feed_forward.down_proj.weight)
    child.layers.insert(24, new_block)
    if child.config.n_layers != len(child.layers) or len(child.layers) != 49:
        raise AssertionError("grown candidate config and module depth must both equal 49")

    with torch.no_grad():
        child_logits = child(train_batch["input_ids"])["logits"]
    if not torch.equal(initial_logits, child_logits):
        raise AssertionError("candidate must preserve the initial 48-layer function exactly")
    del initial_logits, child_logits

    candidate_initial_validation_loss = evaluate(child, validation_batch)
    if candidate_initial_validation_loss != initial_validation_loss:
        raise AssertionError("initial 48/49 validation losses must match exactly")

    output_parameters = [
        new_block.attention.o_proj.weight,
        new_block.feed_forward.down_proj.weight,
    ]
    output_ids = {id(parameter) for parameter in output_parameters}
    stage_b_parameters = [
        parameter for parameter in new_block.parameters()
        if id(parameter) not in output_ids
    ]
    for parameter in stage_b_parameters:
        parameter.requires_grad_(False)

    # Stage A: train the 48-layer backbone and only the new block's two output
    # projections. Frozen upstream weights are excluded from AdamW.
    optimizer = torch.optim.AdamW(
        [p for p in child.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    candidate_train_losses = [train_step(child, optimizer, train_batch)]
    if not all(p.grad is None for p in stage_b_parameters):
        raise AssertionError("stage-A upstream parameters must remain grad=None")
    if not all(float(p.detach().norm().item()) > 0.0 for p in output_parameters):
        raise AssertionError("stage A failed to move both output projections")

    # Stage B: add upstream parameters without resetting optimizer state.
    for parameter in stage_b_parameters:
        parameter.requires_grad_(True)
    optimizer.add_param_group({"params": stage_b_parameters})

    stage_b_grad_norms = None
    for step in range(1, TRAIN_STEPS):
        child.train()
        optimizer.zero_grad(set_to_none=True)
        loss = child(**train_batch)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite candidate loss")
        loss.backward()
        if step == 1:
            named = dict(new_block.named_parameters())
            required = (
                "attention.q_proj.weight", "attention.k_proj.weight",
                "attention.v_proj.weight", "feed_forward.gate_proj.weight",
                "feed_forward.up_proj.weight",
            )
            stage_b_grad_norms = {
                name: float(named[name].grad.norm().item())
                for name in required
            }
            if not all(value > 0.0 for value in stage_b_grad_norms.values()):
                raise AssertionError("stage-B upstream gradient paths must all be nonzero")
        torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None],
            1.0,
        )
        optimizer.step()
        candidate_train_losses.append(float(loss.detach().item()))

    candidate_validation_loss = evaluate(child, validation_batch)
    candidate_parameters = sum(p.numel() for p in child.parameters())
    new_block_parameters = sum(p.numel() for p in new_block.parameters())
    result = {
        "seed": seed,
        "baseline_48_layer": {
            "parameters": baseline_parameters,
            "initial_validation_loss": initial_validation_loss,
            "train_loss_by_update": baseline_train_losses,
            "final_validation_loss": baseline_validation_loss,
            "validation_loss_delta": baseline_validation_loss - initial_validation_loss,
        },
        "grown_49_layer": {
            "parameters": candidate_parameters,
            "new_block_parameters": new_block_parameters,
            "insertion_position": 24,
            "stage_a_updates": 1,
            "stage_b_updates": TRAIN_STEPS - 1,
            "initial_validation_loss": candidate_initial_validation_loss,
            "train_loss_by_update": candidate_train_losses,
            "final_validation_loss": candidate_validation_loss,
            "validation_loss_delta": candidate_validation_loss - candidate_initial_validation_loss,
            "stage_b_upstream_gradient_norms": stage_b_grad_norms,
        },
        "grown_minus_baseline_final_validation_loss": (
            candidate_validation_loss - baseline_validation_loss
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del optimizer, child, new_block
    gc.collect()
    return result


def main() -> None:
    torch.set_num_threads(2)
    started = time.perf_counter()
    config = make_config()
    train_batch = make_batch([0, 2, 4, 6, 8, 10, 12, 14])
    validation_batch = make_batch([1, 3, 5, 7, 9, 11, 13, 15])
    results = [run_seed(seed, config, train_batch, validation_batch) for seed in SEEDS]
    differences = [row["grown_minus_baseline_final_validation_loss"] for row in results]
    baseline_losses = [row["baseline_48_layer"]["final_validation_loss"] for row in results]
    grown_losses = [row["grown_49_layer"]["final_validation_loss"] for row in results]
    baseline_parameters = results[0]["baseline_48_layer"]["parameters"]
    candidate_parameters = results[0]["grown_49_layer"]["parameters"]

    mean_difference = statistics.mean(differences)
    difference_stdev = statistics.stdev(differences)
    standard_error = difference_stdev / sqrt(len(differences))
    # Two-sided 95% Student-t critical value for df=9 (the fixed ten-seed design).
    t_critical_95 = 2.262157
    confidence_interval_95 = [
        mean_difference - t_critical_95 * standard_error,
        mean_difference + t_critical_95 * standard_error,
    ]

    payload = {
        "experiment": "48-layer continuation vs staged 48-to-49 growth",
        "scope": (
            "three-seed fixed synthetic modular-next-token task; shared initialization "
            "per seed; same eight training batches/updates and validation set"
        ),
        "task": {
            "rule": "next token increments by one modulo 16 over token IDs 4..19",
            "train_starts": [0, 2, 4, 6, 8, 10, 12, 14],
            "validation_starts": [1, 3, 5, 7, 9, 11, 13, 15],
            "sequence_length": 8,
        },
        "controls": {
            "seeds": list(SEEDS),
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "updates_per_candidate": TRAIN_STEPS,
            "training_sequences_per_update": 8,
            "tokens_per_update": 64,
            "initialization_shared_per_seed": True,
            "initial_logits_bitwise_equal_per_seed": True,
            "compute_budget_note": (
                "Updates and tokens are matched; 49-layer candidate performs "
                "approximately one additional block of forward/backward compute "
                "per update, so this is not an exact FLOP-matched comparison."
            ),
        },
        "parameters": {
            "baseline_48_layer": baseline_parameters,
            "grown_49_layer": candidate_parameters,
            "new_block": candidate_parameters - baseline_parameters,
            "relative_parameter_increase": (
                candidate_parameters - baseline_parameters
            ) / baseline_parameters,
        },
        "per_seed": results,
        "aggregate": {
            "mean_baseline_final_validation_loss": statistics.mean(baseline_losses),
            "mean_grown_final_validation_loss": statistics.mean(grown_losses),
            "mean_grown_minus_baseline_final_validation_loss": mean_difference,
            "stdev_grown_minus_baseline_final_validation_loss": difference_stdev,
            "standard_error_of_paired_difference": standard_error,
            "paired_difference_95_percent_t_interval": confidence_interval_95,
            "grown_candidate_win_count": sum(value < 0.0 for value in differences),
            "baseline_win_count": sum(value > 0.0 for value in differences),
            "exact_tie_count": sum(value == 0.0 for value in differences),
            "seed_count": len(SEEDS),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": peak_rss_bytes(),
        },
        "decision_boundary": (
            "Three-seed exploratory toy-task comparison only. No claim of broad "
            "language improvement, old-task retention, continual-learning safety, "
            "or exact FLOP parity. A near-zero result means no demonstrated gain."
        ),
    }
    output = Path("artifacts/native_transformer_growth_task_comparison.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
