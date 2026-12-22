"""Paired trained-parent 48->49 growth pilot.

All arms branch from the same trained 48-layer checkpoint per seed, including
the restored AdamW state. This is a synthetic modular-arithmetic pilot, not a
language-capability benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch

from adgi.native_training import load_native_checkpoint, save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, TransformerBlock, build_model

OLD_OPERATIONS = {4: 1, 5: 2, 6: -1, 7: -2}
BRANCHES = ("frozen_parent_49", "joint_parent_49", "continue_parent_48")
DEFAULT_SEEDS = (20261241, 20261242)
BATCH_SIZE = 32
VALIDATION_SIZE = 512
TOTAL_UPDATES = 96
STAGE_A_UPDATES = 1
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
CLIP_NORM = 1.0


def make_batch(seed: int, batch_size: int, *, task: str, validation: bool) -> dict[str, torch.Tensor]:
    """Build old single-op or two-step composition examples using only seen tokens."""
    if task not in ("old", "composition"):
        raise ValueError("task must be 'old' or 'composition'")
    rng = random.Random(seed)
    rows, labels, masks = [], [], []
    value_range = range(24, 32) if (task == "composition" and validation) else range(16, 24) if task == "composition" else range(16, 32)
    operation_tokens = tuple(OLD_OPERATIONS)
    for _ in range(batch_size):
        first = rng.choice(operation_tokens)
        value = rng.choice(tuple(value_range))
        if task == "old":
            target = 16 + ((value - 16 + OLD_OPERATIONS[first]) % 16)
            rows.append([first, value, target, 0])
            labels.append([-100, -100, target, -100])
            masks.append([1, 1, 1, 0])
        else:
            second = rng.choice(operation_tokens)
            target = 16 + ((value - 16 + OLD_OPERATIONS[first] + OLD_OPERATIONS[second]) % 16)
            rows.append([first, second, value, target])
            labels.append([-100, -100, -100, target])
            masks.append([1, 1, 1, 1])
    return {
        "input_ids": torch.tensor(rows, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
    }


def make_mixed_batch(seed: int, batch_size: int) -> dict[str, torch.Tensor]:
    """A fixed 50/50 old-task/new-composition batch for every training update."""
    if batch_size % 2:
        raise ValueError("mixed batch size must be even")
    old = make_batch(seed * 2 + 1, batch_size // 2, task="old", validation=False)
    new = make_batch(seed * 2 + 2, batch_size // 2, task="composition", validation=False)
    merged = {key: torch.cat((old[key], new[key]), dim=0) for key in old}
    order = torch.randperm(batch_size, generator=torch.Generator().manual_seed(seed + 31))
    return {key: value[order] for key, value in merged.items()}


def evaluate(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(**batch)
        targets = batch["labels"][:, 1:]
        mask = targets.ne(-100)
        predictions = output["logits"][:, :-1].argmax(dim=-1)
        accuracy = float((predictions.eq(targets) & mask).sum().item() / mask.sum().item())
        loss = float(output["loss"].item())
    model.train(was_training)
    return {"loss": loss, "accuracy": accuracy}


def clip_optimizer_gradients(optimizer: torch.optim.Optimizer) -> float:
    parameters = [
        parameter for group in optimizer.param_groups
        for parameter in group["params"] if parameter.grad is not None
    ]
    if not parameters:
        return 0.0
    return float(torch.nn.utils.clip_grad_norm_(parameters, CLIP_NORM).item())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_parent(checkpoint_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    metadata = load_native_checkpoint(checkpoint_path, model, optimizer=optimizer, map_location="cpu")
    if not metadata["optimizer_state_restored"]:
        raise AssertionError("parent AdamW state was not restored")
    if int(metadata["training_state"]["global_step"]) <= 0:
        raise AssertionError("parent checkpoint has no completed training updates")
    return model, optimizer, metadata


def branch_from_checkpoint(
    checkpoint_path: Path,
    *,
    insert_new_layer: bool,
    block_rng_state: torch.Tensor,
):
    model, optimizer, metadata = load_parent(checkpoint_path)
    parent_parameters = list(model.parameters())
    parent_initial = [(parameter, parameter.detach().clone()) for parameter in parent_parameters]
    block = None
    if insert_new_layer:
        torch.set_rng_state(block_rng_state.clone())
        model.config = NativeTransformerConfig(**{**model.config.to_dict(), "n_layers": 49})
        block = TransformerBlock(model.config)
        torch.nn.init.zeros_(block.attention.o_proj.weight)
        torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
        model.layers.insert(24, block)
        if len(model.layers) != 49:
            raise AssertionError("inserted model must contain exactly 49 layers")
    return model, optimizer, block, parent_initial, metadata


def block_contribution(model, block, old_batch, new_batch):
    saved_attention = block.attention.o_proj.weight.detach().clone()
    saved_down = block.feed_forward.down_proj.weight.detach().clone()
    try:
        full_old = evaluate(model, old_batch)
        full_new = evaluate(model, new_batch)
        with torch.no_grad():
            block.attention.o_proj.weight.zero_()
            block.feed_forward.down_proj.weight.zero_()
        bypass_old = evaluate(model, old_batch)
        bypass_new = evaluate(model, new_batch)
        return {
            "full_model": {"old_task": full_old, "new_task": full_new},
            "bypassed_new_block": {"old_task": bypass_old, "new_task": bypass_new},
            "old_task_loss_improvement": bypass_old["loss"] - full_old["loss"],
            "old_task_accuracy_improvement": full_old["accuracy"] - bypass_old["accuracy"],
            "new_task_loss_improvement": bypass_new["loss"] - full_new["loss"],
            "new_task_accuracy_improvement": full_new["accuracy"] - bypass_new["accuracy"],
        }
    finally:
        with torch.no_grad():
            block.attention.o_proj.weight.copy_(saved_attention)
            block.feed_forward.down_proj.weight.copy_(saved_down)


def run_branch(
    seed: int,
    checkpoint_path: Path,
    branch_name: str,
    train_batches: list[dict[str, torch.Tensor]],
    old_validation: dict[str, torch.Tensor],
    new_validation: dict[str, torch.Tensor],
    block_rng_state: torch.Tensor,
    checkpoint_output: Path,
) -> dict:
    insert = branch_name != "continue_parent_48"
    model, optimizer, block, parent_initial, parent_metadata = branch_from_checkpoint(
        checkpoint_path, insert_new_layer=insert, block_rng_state=block_rng_state
    )
    parent_ids = {id(parameter) for parameter, _ in parent_initial}
    if block is None:
        new_output_parameters, new_upstream_parameters = [], []
    else:
        new_output_parameters = [block.attention.o_proj.weight, block.feed_forward.down_proj.weight]
        output_ids = {id(parameter) for parameter in new_output_parameters}
        new_upstream_parameters = [
            parameter for parameter in block.parameters() if id(parameter) not in output_ids
        ]
        for parameter in new_upstream_parameters:
            parameter.requires_grad_(False)
        if branch_name == "frozen_parent_49":
            for parameter, _ in parent_initial:
                parameter.requires_grad_(False)
        optimizer.add_param_group({"params": new_output_parameters})

    initial_old_metrics = evaluate(model, old_validation)
    initial_new_metrics = evaluate(model, new_validation)
    initial_logits_batch = train_batches[0]
    reference_model, _, _, _, _ = branch_from_checkpoint(
        checkpoint_path, insert_new_layer=False, block_rng_state=block_rng_state
    )
    with torch.no_grad():
        reference_logits = reference_model(initial_logits_batch["input_ids"], attention_mask=initial_logits_batch["attention_mask"])["logits"]
        grown_logits = model(initial_logits_batch["input_ids"], attention_mask=initial_logits_batch["attention_mask"])["logits"]
    if not torch.equal(reference_logits, grown_logits):
        raise AssertionError("49-layer insertion must preserve parent logits exactly at initialization")
    del reference_model, reference_logits, grown_logits

    trace = []
    diagnostic_updates = sorted({1, 16, 32, 64, TOTAL_UPDATES})
    for update, batch in enumerate(train_batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"non-finite loss in {branch_name}, seed={seed}, update={update}")
        loss.backward()
        clip_optimizer_gradients(optimizer)
        optimizer.step()
        if block is not None and update == STAGE_A_UPDATES:
            for parameter in new_upstream_parameters:
                parameter.requires_grad_(True)
            optimizer.add_param_group({"params": new_upstream_parameters})
        if update in diagnostic_updates:
            full_old = evaluate(model, old_validation)
            full_new = evaluate(model, new_validation)
            contribution = (
                block_contribution(model, block, old_validation, new_validation)
                if block is not None else None
            )
            parent_delta_sq = sum(
                float((parameter.detach() - initial).square().sum().item())
                for parameter, initial in parent_initial
            )
            trace.append({
                "update": update,
                "train_loss": float(loss.detach().item()),
                "full_model_validation": {"old_task": full_old, "new_task": full_new},
                "new_block_causal_ablation": contribution,
                "parent_parameter_drift_l2": parent_delta_sq ** 0.5,
            })

    old_metrics = evaluate(model, old_validation)
    new_metrics = evaluate(model, new_validation)
    parent_delta_sq = sum(
        float((parameter.detach() - initial).square().sum().item())
        for parameter, initial in parent_initial
    )
    contribution = block_contribution(model, block, old_validation, new_validation) if block is not None else None
    parent_drift = parent_delta_sq ** 0.5
    output_config = model.config.to_dict()
    save_native_checkpoint(
        checkpoint_output,
        model,
        optimizer=optimizer,
        training_state={
            "global_step": int(parent_metadata["training_state"]["global_step"]) + TOTAL_UPDATES,
            "completed_epochs": 0,
            "resume_supported": True,
            "training_stage": "stage_b" if insert else "continued_training",
            "freeze_policy": {
                "parent": (
                    "frozen" if branch_name == "frozen_parent_49"
                    else "trainable" if branch_name in ("joint_parent_49", "continue_parent_48")
                    else "not_applicable"
                ),
                "new_block_output": "trainable" if insert else "not_applicable",
                "new_block_upstream": "trainable" if insert else "not_applicable",
            },
            "training_config": {
                "experiment": "trained-parent-48-to-49-growth-pilot-v2",
                "branch": branch_name,
                "seed": seed,
                "mixed_task_updates": TOTAL_UPDATES,
                "stage_a_updates": STAGE_A_UPDATES if insert else 0,
                "parent_checkpoint_sha256": sha256_file(checkpoint_path),
            },
        },
        tokenizer_metadata={"kind": "synthetic-token-task-v1"},
    )
    return {
        "seed": seed,
        "branch": branch_name,
        "layers": len(model.layers),
        "parent_checkpoint_global_step": int(parent_metadata["training_state"]["global_step"]),
        "optimizer_state_restored": bool(parent_metadata["optimizer_state_restored"]),
        "initial_logits_bitwise_equal": True,
        "initial_old_task_validation": initial_old_metrics,
        "initial_new_task_validation": initial_new_metrics,
        "old_task_validation": old_metrics,
        "new_task_validation": new_metrics,
        "parent_parameter_update_l2": parent_drift,
        "new_block_contribution": contribution,
        "trace": trace,
        "output_checkpoint": {
            "file": checkpoint_output.name,
            "sha256": sha256_file(checkpoint_output),
            "bytes": checkpoint_output.stat().st_size,
            "model_config_layers": output_config["n_layers"],
        },
    }


def run_seed(seed: int, checkpoint_dir: Path, output_dir: Path, total_updates: int):
    parent_checkpoint = checkpoint_dir / f"trained_parent_seed_{seed}.pt"
    if not parent_checkpoint.is_file():
        raise FileNotFoundError(f"missing trained parent checkpoint: {parent_checkpoint}")
    train_rng = random.Random(seed + 1_700_000)
    train_batches = [
        make_mixed_batch(train_rng.randrange(1, 2**31), BATCH_SIZE)
        for _ in range(total_updates)
    ]
    old_validation = make_batch(seed + 900_000, VALIDATION_SIZE, task="old", validation=True)
    new_validation = make_batch(seed + 1_900_000, VALIDATION_SIZE, task="composition", validation=True)
    torch.manual_seed(seed + 2_700_000)
    block_rng_state = torch.random.get_rng_state().clone()
    results = []
    for branch in BRANCHES:
        checkpoint_output = output_dir / f"{branch}_seed_{seed}.pt"
        results.append(run_branch(
            seed, parent_checkpoint, branch, train_batches,
            old_validation, new_validation, block_rng_state, checkpoint_output,
        ))
    return {
        "seed": seed,
        "parent_checkpoint": {
            "file": parent_checkpoint.name,
            "sha256": sha256_file(parent_checkpoint),
        },
        "branches": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", default="artifacts/trained_parent_growth_pilot_checkpoints")
    parser.add_argument("--checkpoint-output-dir", default="artifacts/trained_parent_growth_branch_checkpoints")
    parser.add_argument("--output", default="artifacts/trained_parent_growth_branches.json")
    parser.add_argument("--total-updates", type=int, default=TOTAL_UPDATES)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)
    if args.total_updates <= STAGE_A_UPDATES:
        parser.error("--total-updates must exceed the Stage A update count")
    if not args.seeds:
        parser.error("at least one seed is required")
    torch.set_num_threads(2)
    started = time.perf_counter()
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.checkpoint_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed = [
        run_seed(seed, checkpoint_dir, output_dir, args.total_updates)
        for seed in args.seeds
    ]
    branch_summary = {}
    for branch in BRANCHES:
        rows = [next(item for item in seed["branches"] if item["branch"] == branch) for seed in per_seed]
        branch_summary[branch] = {
            "mean_old_task_accuracy": statistics.mean(row["old_task_validation"]["accuracy"] for row in rows),
            "mean_new_task_accuracy": statistics.mean(row["new_task_validation"]["accuracy"] for row in rows),
            "mean_parent_parameter_update_l2": statistics.mean(row["parent_parameter_update_l2"] for row in rows),
            "per_seed_old_task_accuracy": [row["old_task_validation"]["accuracy"] for row in rows],
            "per_seed_new_task_accuracy": [row["new_task_validation"]["accuracy"] for row in rows],
        }
    payload = {
        "experiment": "trained-parent 48-to-49 paired growth pilot v2",
        "task": {
            "old_task": "four modular +/-1,+/-2 operations, operation tokens 4..7, values 16..31",
            "new_task": "two-step compositions of the already-trained modular +/-1,+/-2 operations; only seen operation tokens 4..7",
            "new_task_train_values": "16..23",
            "new_task_validation_values": "24..31 (held-out value range)",
            "training_mixture": "every update uses a 50/50 batch mixture of old single-operation examples and new two-step compositions",
            "input_layout": "old: [operation,value,target,PAD]; composition: [operation_1,operation_2,value,target]; attention mask excludes old-task PAD",
            "vocabulary_constraint": "all input operation and value tokens were present in the trained parent task; no novel input token embeddings",
            "labels": "causal next-token prediction at final sequence position",
        },
        "controls": {
            "seeds": args.seeds,
            "branches": list(BRANCHES),
            "same_trained_parent_checkpoint_per_seed": True,
            "same_restored_parent_adamw_state": True,
            "same_mixed_old_and_composition_batches_per_seed": True,
            "same_new_block_initialization_per_seed": True,
            "initial_49_layer_logits_bitwise_equal_to_48_layer_parent": True,
            "total_mixed_task_updates_per_branch": args.total_updates,
            "stage_a_updates": STAGE_A_UPDATES,
            "batch_size": BATCH_SIZE,
            "validation_examples_per_task": VALIDATION_SIZE,
            "optimizer": "restored AdamW parent state; new block added as new parameter groups",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": "global norm across all optimizer parameters with gradients",
            "compute_fairness": "same update and token budgets; 49-layer branches perform more per-step compute than 48-layer control; no claim of FLOPs parity",
            "statistics": "two-seed pilot; report per-seed and means only, no confirmatory confidence intervals",
        },
        "aggregate": branch_summary,
        "per_seed": per_seed,
        "runtime": {"torch": torch.__version__, "threads": torch.get_num_threads(), "elapsed_seconds": time.perf_counter() - started},
        "decision_boundary": "Pilot only. A larger-seed confirmatory run is required before claiming trained-parent growth preserves old knowledge or adds generalizable ability.",
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
