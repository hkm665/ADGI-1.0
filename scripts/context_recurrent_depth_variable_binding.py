"""Shared-weight recurrent-depth LCSI variable-binding experiment.

The same Transformer block is unrolled 1/2/4/8 times. This isolates additional
iterative computation from adding a fresh parameter set at each layer.
Synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
import json
import os
import platform
import random
import statistics
from pathlib import Path

import torch
from torch import nn

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_multihop_variable_binding_experiment import (
    BATCH_SIZE, CONSTANT_IDS, EVAL_DEPTHS, EVAL_PROGRAMS_PER_DEPTH,
    MIN_ACCURACY, SEEDS, TRAIN_DEPTHS, encode_batch, make_program,
    resolve_program,
)

RECURRENT_DEPTHS = (1, 2, 4, 8)
STEPS = 600



def github_provenance():
    event = {}
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path and Path(event_path).is_file():
        try:
            event = json.loads(Path(event_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            event = {}
    pull_request = event.get("pull_request", {}) if isinstance(event, dict) else {}
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_ref": os.environ.get("GITHUB_REF"),
        "github_event_name": os.environ.get("GITHUB_EVENT_NAME"),
        "github_event_pull_request_number": event.get("number") if isinstance(event, dict) else None,
        "github_event_pull_request_head_sha": pull_request.get("head", {}).get("sha"),
        "github_event_pull_request_base_sha": pull_request.get("base", {}).get("sha"),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_generator_sha256": hashlib.sha256(
            Path(__file__).with_name("context_multihop_variable_binding_experiment.py").read_bytes()
        ).hexdigest(),
    }

def build_recurrent_model(seed: int, depth: int):
    if depth not in RECURRENT_DEPTHS:
        raise ValueError(f"depth must be one of {RECURRENT_DEPTHS}")
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=8, dropout=0.0, context_types=6,
        tie_embeddings=False, enable_lcsi=True,
        enable_lcsi_role_conditioning=False,
        enable_lcsi_role_output_readout=False,
    )
    model = build_model(config)
    # Reuse the exact same block object at every recurrent step. ModuleList
    # preserves the normal forward/generate/cache code path; parameters() and
    # optimizers deduplicate shared Parameter objects.
    shared_block = model.layers[0]
    model.layers = nn.ModuleList([shared_block for _ in range(depth)])
    # Keep every non-recurrent parameter (embeddings, final norm, LM head and
    # LCSI record encoder) initialized from the same RNG trajectory at all
    # depths; only after construction update the immutable config metadata.
    model.config = replace(config, n_layers=depth)
    if not all(layer is shared_block for layer in model.layers):
        raise AssertionError("recurrent blocks are not tied by object identity")
    return model


def train_seed(seed: int, depth: int, *, steps: int = STEPS):
    if steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    rng = random.Random(seed + 101)
    model = build_recurrent_model(seed, depth)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0)
    losses = []
    schedule_digest = hashlib.sha256()
    for _ in range(steps):
        programs = [make_program(rng, rng.choice(TRAIN_DEPTHS)) for _ in range(BATCH_SIZE)]
        for program in programs:
            rng.shuffle(program["records"])
        # Hash the exact ordered record tensors presented to the model, not
        # merely the pre-shuffle logical programs.
        schedule_row = [{
            "depth": p["depth"], "query_variable": p["query_variable"],
            "target": p["target"], "records": p["records"],
        } for p in programs]
        schedule_digest.update(json.dumps(schedule_row, sort_keys=True).encode("utf-8") + b"\n")
        x, labels, record_ids, record_types, record_masks = encode_batch(
            programs, [0] * len(programs),
        )
        state_vectors, state_mask = model.encode_cognitive_state_records(
            record_ids, record_types, record_masks,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(
            x, labels=labels, cognitive_state_vectors=state_vectors,
            cognitive_state_mask=state_mask, cognitive_state_mode="cross_attention",
        )
        loss = output["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite recurrent-depth training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    changed = {
        name: not torch.equal(initial[name], parameter.detach())
        for name, parameter in model.named_parameters()
    }
    model.eval()
    return model, {
        "seed": seed,
        "recurrent_depth": depth,
        "steps": steps,
        "unique_parameter_count": sum(p.numel() for p in model.parameters()),
        "training_batch_schedule_sha256": schedule_digest.hexdigest(),
        "state_dict_tensor_count": len(model.state_dict()),
        "initialization_changed": any(changed.values()),
        "changed_parameter_count": sum(changed.values()),
        "train_loss_first_20_mean": statistics.mean(losses[:min(20, len(losses))]),
        "train_loss_last_20_mean": statistics.mean(losses[-min(20, len(losses)):]),
    }


def rename_program(program, rng: random.Random):
    renamed = dict(program)
    mapping = dict(zip(
        range(10, 22), rng.sample(list(range(10, 22)), 12),
    ))
    renamed["query_variable"] = mapping[program["query_variable"]]
    renamed["path"] = [mapping[value] for value in program["path"]]
    renamed["records"] = [
        (mapping[left], op, mapping[right] if right in mapping else right)
        for left, op, right in program["records"]
    ]
    return renamed


def counterfactual_program(program):
    changed = dict(program)
    if program["target"] not in CONSTANT_IDS:
        raise ValueError("program target must be one of CONSTANT_IDS")
    target_index = CONSTANT_IDS.index(program["target"])
    # A cyclic successor is a bijection over the constant inventory, avoiding
    # the strong class imbalance caused by always choosing the first alternative.
    alternative = CONSTANT_IDS[(target_index + 1) % len(CONSTANT_IDS)]
    terminal_variable = program["path"][-1]
    changed["records"] = [
        (left, op, alternative if left == terminal_variable else right)
        for left, op, right in program["records"]
    ]
    changed["target"] = alternative
    return changed


@torch.no_grad()
def predict_pairs(model, programs, *, seed: int):
    rng = random.Random(seed)
    expanded = []
    permutation_rows = []
    for program in programs:
        permutation = list(range(len(program["records"])))
        rng.shuffle(permutation)
        permutation_rows.append(permutation)
        sampled = dict(program)
        sampled["records"] = [program["records"][index] for index in permutation]
        reverse = dict(program)
        reverse["records"] = list(reversed(sampled["records"]))
        expanded.extend((sampled, reverse))
    permutation_digest = hashlib.sha256(
        json.dumps(permutation_rows, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    x, _, record_ids, record_types, record_masks = encode_batch(
        expanded, [0] * len(expanded),
    )
    generated = model.generate(
        x[:, :4], max_new_tokens=1,
        cognitive_state_input_ids=record_ids,
        cognitive_state_type_ids=record_types,
        cognitive_state_attention_mask=record_masks,
        cognitive_state_mode="cross_attention",
    )
    predictions = generated[:, 4].tolist()
    targets = [p["target"] for p in expanded]
    correct = [int(a == b) for a, b in zip(predictions, targets)]
    pairs = len(programs)
    return {
        "accuracy": sum(correct) / max(len(correct), 1),
        "sampled_order_accuracy": sum(correct[0::2]) / pairs,
        "reverse_order_accuracy": sum(correct[1::2]) / pairs,
        "record_order_invariant_rate": sum(
            predictions[i] == predictions[i + 1]
            for i in range(0, len(predictions), 2)
        ) / pairs,
        "record_order_schedule_sha256": permutation_digest,
        "predictions": predictions,
        "targets": targets,
    }


@torch.no_grad()
def evaluate_depth(model, depth: int, *, seed: int):
    rng = random.Random(seed * 1009 + depth)
    programs = [make_program(rng, depth) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
    for program in programs:
        value, hops = resolve_program(program)
        if value != program["target"] or hops != depth:
            raise AssertionError("oracle rejected generated multi-hop program")

    renamed_rng = random.Random(seed * 7919 + depth)
    renamed = [rename_program(p, renamed_rng) for p in programs]
    counterfactuals = [counterfactual_program(p) for p in programs]

    # Keep the exact record permutation schedule paired across all three
    # counterfactual conditions; only variable identities or terminal values vary.
    permutation_seed = seed * 13 + depth
    original_result = predict_pairs(model, programs, seed=permutation_seed)
    renamed_result = predict_pairs(model, renamed, seed=permutation_seed)
    counterfactual_result = predict_pairs(model, counterfactuals, seed=permutation_seed)
    paired_order_schedule_identical = (
        original_result["record_order_schedule_sha256"]
        == renamed_result["record_order_schedule_sha256"]
        == counterfactual_result["record_order_schedule_sha256"]
    )
    return {
        "depth": depth,
        "programs": len(programs),
        "original": {k: v for k, v in original_result.items() if k not in ("predictions", "targets")},
        "variable_renaming": {k: v for k, v in renamed_result.items() if k not in ("predictions", "targets")},
        "terminal_value_counterfactual": {
            k: v for k, v in counterfactual_result.items() if k not in ("predictions", "targets")
        },
        "counterfactual_changed_prediction_rate": sum(
            int(a != b) for a, b in zip(
                original_result["predictions"][0::2],
                counterfactual_result["predictions"][0::2],
            )
        ) / len(programs),
        "record_order_schedule_identical_across_conditions": paired_order_schedule_identical,
        "record_order_schedule_sha256": original_result["record_order_schedule_sha256"],
    }


def all_training_arms_updated(results):
    """Return true only when every formal seed/depth arm changed parameters."""
    return bool(results) and all(
        row.get("training", {}).get("initialization_changed") is True
        and row.get("training", {}).get("changed_parameter_count", 0) > 0
        for row in results
    )


def main(output_path="artifacts/context_recurrent_depth_variable_binding.json", steps=STEPS):
    torch.set_num_threads(1)
    results = []
    for depth in RECURRENT_DEPTHS:
        for seed in SEEDS:
            model, training = train_seed(seed, depth, steps=steps)
            depth_rows = [
                evaluate_depth(model, eval_depth, seed=seed)
                for eval_depth in EVAL_DEPTHS
            ]
            results.append({
                "seed": seed,
                "recurrent_depth": depth,
                "training": training,
                "depth_results": depth_rows,
            })
    by_depth = {}
    for recurrent_depth in RECURRENT_DEPTHS:
        rows = [r for r in results if r["recurrent_depth"] == recurrent_depth]
        by_depth[str(recurrent_depth)] = {
            "unique_parameter_count_min": min(r["training"]["unique_parameter_count"] for r in rows),
            "unique_parameter_count_max": max(r["training"]["unique_parameter_count"] for r in rows),
            "per_eval_depth": {
                str(eval_depth): {
                    "min_seed_original_accuracy": min(
                        r["depth_results"][eval_depth - 1]["original"]["accuracy"] for r in rows
                    ),
                    "min_seed_renaming_accuracy": min(
                        r["depth_results"][eval_depth - 1]["variable_renaming"]["accuracy"] for r in rows
                    ),
                    "min_seed_counterfactual_accuracy": min(
                        r["depth_results"][eval_depth - 1]["terminal_value_counterfactual"]["accuracy"] for r in rows
                    ),
                    "min_seed_order_invariance": min(
                        r["depth_results"][eval_depth - 1]["original"]["record_order_invariant_rate"] for r in rows
                    ),
                    "min_seed_renaming_order_invariance": min(
                        r["depth_results"][eval_depth - 1]["variable_renaming"]["record_order_invariant_rate"] for r in rows
                    ),
                    "min_seed_counterfactual_order_invariance": min(
                        r["depth_results"][eval_depth - 1]["terminal_value_counterfactual"]["record_order_invariant_rate"] for r in rows
                    ),
                    "min_seed_counterfactual_changed_rate": min(
                        r["depth_results"][eval_depth - 1]["counterfactual_changed_prediction_rate"] for r in rows
                    ),
                }
                for eval_depth in EVAL_DEPTHS
            },
        }

    gates = {}
    for recurrent_depth in RECURRENT_DEPTHS:
        summary = by_depth[str(recurrent_depth)]["per_eval_depth"]
        gates[f"r{recurrent_depth}_all_original_depths_accuracy"] = all(
            summary[str(d)]["min_seed_original_accuracy"] >= MIN_ACCURACY for d in EVAL_DEPTHS
        )
        gates[f"r{recurrent_depth}_all_renaming_depths_accuracy"] = all(
            summary[str(d)]["min_seed_renaming_accuracy"] >= MIN_ACCURACY for d in EVAL_DEPTHS
        )
        gates[f"r{recurrent_depth}_all_counterfactual_depths_accuracy"] = all(
            summary[str(d)]["min_seed_counterfactual_accuracy"] >= MIN_ACCURACY for d in EVAL_DEPTHS
        )
        gates[f"r{recurrent_depth}_all_depths_order_invariant"] = all(
            summary[str(d)]["min_seed_order_invariance"] == 1.0 for d in EVAL_DEPTHS
        )
        gates[f"r{recurrent_depth}_all_renaming_depths_order_invariant"] = all(
            summary[str(d)]["min_seed_renaming_order_invariance"] == 1.0 for d in EVAL_DEPTHS
        )
        gates[f"r{recurrent_depth}_all_counterfactual_depths_order_invariant"] = all(
            summary[str(d)]["min_seed_counterfactual_order_invariance"] == 1.0 for d in EVAL_DEPTHS
        )
        gates[f"r{recurrent_depth}_all_depths_counterfactual_sensitive"] = all(
            summary[str(d)]["min_seed_counterfactual_changed_rate"] >= MIN_ACCURACY
            for d in EVAL_DEPTHS
        )
    # Every formal seed × recurrent-depth arm must have changed parameters.
    # The per-arm evidence is already recorded in each training row; make it
    # part of scientific acceptance rather than merely descriptive metadata.
    gates["all_seed_recurrent_depth_training_arms_updated"] = all(
        row["training"]["initialization_changed"]
        and row["training"]["changed_parameter_count"] > 0
        for row in results
    )
    schedule_matches = all(
        len({r["training"]["training_batch_schedule_sha256"] for r in results if r["seed"] == seed}) == 1
        for seed in SEEDS
    )
    counterfactual_order_schedules_match = all(
        depth_row["record_order_schedule_identical_across_conditions"]
        for row in results for depth_row in row["depth_results"]
    )
    parameter_counts = [
        by_depth[str(d)]["unique_parameter_count_min"] for d in RECURRENT_DEPTHS
    ]
    gates["parameter_count_constant_across_recurrent_depths"] = len(set(parameter_counts)) == 1
    gates["paired_training_schedule_identical_across_recurrent_depths"] = schedule_matches
    gates["paired_eval_record_order_schedule_identical_across_counterfactuals"] = counterfactual_order_schedules_match
    result = {
        "schema_version": 1,
        "experiment": "ADGI LCSI shared-weight recurrent-depth variable binding",
        "scope": "synthetic mechanism evidence only; not natural-language or production evidence",
        "architecture": "one TransformerBlock object reused at every recurrent depth",
        "environment": github_provenance(),
        "recurrent_depths": list(RECURRENT_DEPTHS),
        "train_depths": list(TRAIN_DEPTHS),
        "evaluation_depths": list(EVAL_DEPTHS),
        "terminal_counterfactual_mapping": {
            str(value): CONSTANT_IDS[(index + 1) % len(CONSTANT_IDS)]
            for index, value in enumerate(CONSTANT_IDS)
        },
        "seeds": list(SEEDS),
        "steps_per_seed": steps,
        "batch_size": BATCH_SIZE,
        "programs_per_eval_depth_per_seed": EVAL_PROGRAMS_PER_DEPTH,
        "minimum_accuracy": MIN_ACCURACY,
        "by_recurrent_depth": by_depth,
        "per_seed": results,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "by_recurrent_depth": by_depth,
        "output": str(path),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_recurrent_depth_variable_binding.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(0 if not result["failed_acceptance_gates"] else 1)
