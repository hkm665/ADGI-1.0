"""Paired 48-vs-49 growth experiment on a broader conditional sequence task.

The rule token selects a modular increment/decrement operation. Training and
validation use disjoint initial-value ranges, with fresh deterministic batches
pre-generated per seed. This is still a synthetic algorithmic task, not an LM
benchmark.
"""
from __future__ import annotations

import gc
import json
import platform
import random
import resource
import statistics
import time
from dataclasses import replace
from math import sqrt
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, TransformerBlock, build_model


SEEDS = tuple(range(20261232, 20261240))
TRAIN_STEPS = 32
TRAIN_BATCH_SIZE = 16
VALIDATION_BATCH_SIZE = 128
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
OPERATIONS = {4: 1, 5: 2, 6: -1, 7: -2}


def peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def make_rule_batch(
    rng: random.Random,
    batch_size: int,
    start_values: range,
) -> dict[str, torch.Tensor]:
    rows = []
    for _ in range(batch_size):
        rule_token = rng.choice(tuple(OPERATIONS))
        value = rng.choice(tuple(start_values))
        row = [rule_token, value]
        step = OPERATIONS[rule_token]
        for _ in range(8):
            value = 16 + ((value - 16 + step) % 16)
            row.append(value)
        rows.append(row)
    tokens = torch.tensor(rows, dtype=torch.long)
    labels = tokens.clone()
    # The initial value is random and cannot be inferred from the rule token.
    # Mask only that target; all eight conditional transitions remain scored.
    labels[:, 1] = -100
    return {"input_ids": tokens, "labels": labels}


def evaluate(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(batch["input_ids"], labels=batch["labels"])
        logits = output["logits"][:, :-1, :]
        targets = batch["labels"][:, 1:]
        mask = targets.ne(-100)
        predictions = logits.argmax(dim=-1)
        accuracy = float((predictions.eq(targets) & mask).sum().item() / mask.sum().item())
        loss = float(output["loss"].item())
    model.train(was_training)
    return loss, accuracy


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
        max_seq_len=10,
        max_position_embeddings=32,
        dropout=0.0,
        ffn_type="swiglu",
    )
    config.validate()
    return config


def run_seed(seed: int, config: NativeTransformerConfig) -> dict:
    torch.manual_seed(seed)
    started = time.perf_counter()
    rng = random.Random(seed + 700_000)
    train_batches = [
        make_rule_batch(rng, TRAIN_BATCH_SIZE, range(16, 24))
        for _ in range(TRAIN_STEPS)
    ]
    validation_batch = make_rule_batch(
        random.Random(seed + 900_000), VALIDATION_BATCH_SIZE, range(24, 32)
    )

    initial_model = build_model(config)
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in initial_model.state_dict().items()
    }
    initial_validation_loss, initial_validation_accuracy = evaluate(initial_model, validation_batch)
    with torch.no_grad():
        initial_logits = initial_model(train_batches[0]["input_ids"])["logits"].detach().clone()

    baseline = initial_model
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    baseline_train_losses = [
        train_step(baseline, baseline_optimizer, batch) for batch in train_batches
    ]
    baseline_validation_loss, baseline_validation_accuracy = evaluate(baseline, validation_batch)
    baseline_parameters = sum(parameter.numel() for parameter in baseline.parameters())
    del baseline_optimizer, baseline, initial_model
    gc.collect()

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
        child_logits = child(train_batches[0]["input_ids"])["logits"]
    if not torch.equal(initial_logits, child_logits):
        raise AssertionError("48-to-49 insertion must preserve initial logits bitwise")
    del initial_logits, child_logits

    candidate_initial_loss, candidate_initial_accuracy = evaluate(child, validation_batch)
    if candidate_initial_loss != initial_validation_loss:
        raise AssertionError("initial validation loss must be identical")
    if candidate_initial_accuracy != initial_validation_accuracy:
        raise AssertionError("initial validation accuracy must be identical")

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

    optimizer = torch.optim.AdamW(
        [parameter for parameter in child.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    candidate_train_losses = [
        train_step(child, optimizer, train_batches[0])
    ]
    if not all(parameter.grad is None for parameter in stage_b_parameters):
        raise AssertionError("stage-A upstream parameters must remain grad=None")
    if not all(float(parameter.detach().norm().item()) > 0.0 for parameter in output_parameters):
        raise AssertionError("stage A must move both new output projections")

    for parameter in stage_b_parameters:
        parameter.requires_grad_(True)
    optimizer.add_param_group({"params": stage_b_parameters})

    stage_b_gradient_norms = None
    for step, batch in enumerate(train_batches[1:], start=1):
        child.train()
        optimizer.zero_grad(set_to_none=True)
        loss = child(**batch)["loss"]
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
            stage_b_gradient_norms = {
                name: float(named[name].grad.norm().item()) for name in required
            }
            if not all(value > 0.0 for value in stage_b_gradient_norms.values()):
                raise AssertionError("stage-B upstream gradient paths must be nonzero")
        torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None],
            1.0,
        )
        optimizer.step()
        candidate_train_losses.append(float(loss.detach().item()))

    candidate_validation_loss, candidate_validation_accuracy = evaluate(child, validation_batch)
    candidate_parameters = sum(parameter.numel() for parameter in child.parameters())
    result = {
        "seed": seed,
        "baseline_48_layer": {
            "parameters": baseline_parameters,
            "initial_validation_loss": initial_validation_loss,
            "initial_validation_accuracy": initial_validation_accuracy,
            "mean_train_loss": statistics.mean(baseline_train_losses),
            "final_validation_loss": baseline_validation_loss,
            "final_validation_accuracy": baseline_validation_accuracy,
        },
        "grown_49_layer": {
            "parameters": candidate_parameters,
            "new_block_parameters": sum(parameter.numel() for parameter in new_block.parameters()),
            "insertion_position": 24,
            "stage_a_updates": 1,
            "stage_b_updates": TRAIN_STEPS - 1,
            "initial_validation_loss": candidate_initial_loss,
            "initial_validation_accuracy": candidate_initial_accuracy,
            "mean_train_loss": statistics.mean(candidate_train_losses),
            "final_validation_loss": candidate_validation_loss,
            "final_validation_accuracy": candidate_validation_accuracy,
            "stage_b_upstream_gradient_norms": stage_b_gradient_norms,
        },
        "grown_minus_baseline_final_validation_loss": candidate_validation_loss - baseline_validation_loss,
        "grown_minus_baseline_final_validation_accuracy": candidate_validation_accuracy - baseline_validation_accuracy,
        "elapsed_seconds": time.perf_counter() - started,
    }
    del optimizer, child, new_block
    gc.collect()
    return result


def interval(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.mean(values)
    stdev = statistics.stdev(values)
    standard_error = stdev / sqrt(len(values))
    # Two-sided 95% Student-t critical value for df=7 (eight paired seeds).
    critical = 2.364624
    return mean, stdev, mean - critical * standard_error, mean + critical * standard_error


def main() -> None:
    torch.set_num_threads(2)
    started = time.perf_counter()
    config = make_config()
    results = [run_seed(seed, config) for seed in SEEDS]
    loss_differences = [row["grown_minus_baseline_final_validation_loss"] for row in results]
    accuracy_differences = [row["grown_minus_baseline_final_validation_accuracy"] for row in results]
    loss_mean, loss_sd, loss_low, loss_high = interval(loss_differences)
    acc_mean, acc_sd, acc_low, acc_high = interval(accuracy_differences)

    payload = {
        "experiment": "paired 48-layer continuation vs staged 48-to-49 growth on conditional modular transitions",
        "task": {
            "rule_tokens": {str(key): value for key, value in OPERATIONS.items()},
            "data_token_ids": [16, 31],
            "sequence_length": 10,
            "train_initial_values": [16, 23],
            "validation_initial_values": [24, 31],
            "masked_target": "random initial data token at label position 1",
            "scored_targets_per_sequence": 8,
        },
        "controls": {
            "seeds": list(SEEDS),
            "updates_per_candidate": TRAIN_STEPS,
            "train_sequences_per_update": TRAIN_BATCH_SIZE,
            "validation_sequences": VALIDATION_BATCH_SIZE,
            "tokens_per_training_update": TRAIN_BATCH_SIZE * 10,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "shared_initialization_per_seed": True,
            "same_precomputed_batches_per_seed": True,
            "initial_logits_bitwise_equal": True,
            "compute_budget_note": "Update and input-token budgets match; the 49-layer candidate computes one extra block per update, so FLOPs are not exactly matched.",
        },
        "aggregate": {
            "mean_baseline_final_validation_loss": statistics.mean(row["baseline_48_layer"]["final_validation_loss"] for row in results),
            "mean_grown_final_validation_loss": statistics.mean(row["grown_49_layer"]["final_validation_loss"] for row in results),
            "paired_loss_difference_mean": loss_mean,
            "paired_loss_difference_stdev": loss_sd,
            "paired_loss_difference_95_percent_t_interval": [loss_low, loss_high],
            "grown_candidate_loss_wins": sum(value < 0 for value in loss_differences),
            "baseline_loss_wins": sum(value > 0 for value in loss_differences),
            "mean_baseline_final_validation_accuracy": statistics.mean(row["baseline_48_layer"]["final_validation_accuracy"] for row in results),
            "mean_grown_final_validation_accuracy": statistics.mean(row["grown_49_layer"]["final_validation_accuracy"] for row in results),
            "paired_accuracy_difference_mean": acc_mean,
            "paired_accuracy_difference_stdev": acc_sd,
            "paired_accuracy_difference_95_percent_t_interval": [acc_low, acc_high],
            "grown_candidate_accuracy_wins": sum(value > 0 for value in accuracy_differences),
            "baseline_accuracy_wins": sum(value < 0 for value in accuracy_differences),
            "seed_count": len(SEEDS),
        },
        "per_seed": results,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": peak_rss_bytes(),
        },
        "decision_boundary": "Eight-seed synthetic conditional-rule evaluation only; no broad language capability, old-task retention, or continual-learning safety claim.",
    }
    output = Path("artifacts/native_transformer_growth_rule_generalization.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
