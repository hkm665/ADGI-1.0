"""Multi-hop variable-binding and distractor generalization through ADGI LCSI.

Training uses reference chains of depth 1-4. Evaluation includes depths 1-8,
including unseen depths 5-8, irrelevant assignment chains, and two record
orders. All evidence is synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model

SEEDS = (1729, 2718, 31415, 42424, 65537)
TRAIN_DEPTHS = (1, 2, 3, 4)
EVAL_DEPTHS = tuple(range(1, 9))
VARIABLE_IDS = tuple(range(10, 22))       # 12 shared variable symbols
CONSTANT_IDS = tuple(range(30, 34))       # shared scalar-value inventory
ASSIGN_ID = 6
BOS_ID, QUERY_ID, SEP_ID = 1, 2, 3
MEMORY_CHANNEL_ID = 2
MAX_RECORDS = len(VARIABLE_IDS)
STEPS = 600
BATCH_SIZE = 32
EVAL_PROGRAMS_PER_DEPTH = 24
MIN_ACCURACY = 0.95


def make_program(rng: random.Random, depth: int, *, distractors: bool = True):
    """Build a terminating chain with unique LHS variables and disjoint distractors."""
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= 8:
        raise ValueError("depth must be an integer from 1 through 8")
    if depth + 1 > len(VARIABLE_IDS):
        raise ValueError("variable inventory is too small for requested depth")
    # Referential depth counts assignment steps, including the final
    # variable-to-constant assignment (matching the published task definition).
    path = rng.sample(VARIABLE_IDS, depth)
    target = rng.choice(CONSTANT_IDS)
    assignments = {}
    for left, right in zip(path[:-1], path[1:]):
        assignments[left] = right
    assignments[path[-1]] = target

    remaining = [v for v in VARIABLE_IDS if v not in set(path)]
    rng.shuffle(remaining)
    if distractors:
        while len(remaining) >= 2:
            chain_size = min(rng.randint(2, 4), len(remaining))
            chain = remaining[:chain_size]
            remaining = remaining[chain_size:]
            for left, right in zip(chain[:-1], chain[1:]):
                assignments[left] = right
            assignments[chain[-1]] = rng.choice(CONSTANT_IDS)
    for variable in remaining:
        assignments[variable] = rng.choice(CONSTANT_IDS)

    records = [(left, ASSIGN_ID, right) for left, right in assignments.items()]
    if len(records) != len(VARIABLE_IDS) or len({r[0] for r in records}) != len(records):
        raise AssertionError("program must contain one assignment per variable")
    return {
        "query_variable": path[0],
        "target": target,
        "depth": depth,
        "records": records,
        "path": path,
    }


def resolve_program(program):
    """Independent symbolic oracle used only to validate generated examples."""
    table = {left: right for left, _, right in program["records"]}
    current = program["query_variable"]
    visited = set()
    hops = 0
    while current not in CONSTANT_IDS:
        if current in visited or current not in table:
            raise ValueError("cyclic or unresolved variable reference")
        visited.add(current)
        current = table[current]
        hops += 1
        if hops > len(VARIABLE_IDS):
            raise ValueError("reference chain exceeded variable inventory")
    return current, hops


def encode_batch(programs, permutations, *, device="cpu"):
    if len(programs) != len(permutations):
        raise ValueError("one permutation is required per program")
    prompts, labels, record_ids, record_types, record_masks = [], [], [], [], []
    for program, permutation in zip(programs, permutations):
        if permutation not in (0, 1):
            raise ValueError("permutation must be 0 (sampled) or 1 (reverse)")
        records = list(program["records"])
        if permutation == 0:
            # Keep sampled record order; the caller randomizes it during training.
            pass
        else:
            records.reverse()
        prompts.append([BOS_ID, QUERY_ID, program["query_variable"], SEP_ID, program["target"]])
        labels.append([-100, -100, -100, -100, program["target"]])
        record_ids.append([list(record) for record in records])
        record_types.append([[MEMORY_CHANNEL_ID] * 3 for _ in records])
        record_masks.append([[1, 1, 1] for _ in records])
    return tuple(torch.tensor(value, dtype=torch.long, device=device) for value in
                 (prompts, labels, record_ids, record_types, record_masks))


def build_model_for_seed(seed):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
        d_ff=64, max_seq_len=8, dropout=0.0, context_types=6,
        tie_embeddings=False, enable_lcsi=True,
        enable_lcsi_role_conditioning=False,
        enable_lcsi_role_output_readout=False,
    )
    return build_model(config)


def train_seed(seed, *, steps=STEPS):
    if steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    rng = random.Random(seed + 101)
    model = build_model_for_seed(seed)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        programs = [make_program(rng, rng.choice(TRAIN_DEPTHS)) for _ in range(BATCH_SIZE)]
        permutations = []
        for program in programs:
            rng.shuffle(program["records"])
            permutations.append(0)
        x, labels, record_ids, record_types, record_masks = encode_batch(programs, permutations)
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
            raise RuntimeError("non-finite training loss")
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
        "seed": seed, "steps": steps, "initialization_changed": any(changed.values()),
        "changed_parameter_count": sum(changed.values()),
        "train_loss_first_20_mean": statistics.mean(losses[:min(20, len(losses))]),
        "train_loss_last_20_mean": statistics.mean(losses[-min(20, len(losses)):]),
    }


@torch.no_grad()
def evaluate_depth(model, depth, *, seed):
    rng = random.Random(seed * 1009 + depth)
    programs = [make_program(rng, depth) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
    for program in programs:
        resolved, hops = resolve_program(program)
        if resolved != program["target"] or hops != depth:
            raise AssertionError("synthetic program oracle mismatch")
    expanded = []
    permutations = []
    for program in programs:
        # Identical logical program, sampled order and exact reverse order.
        sampled = dict(program)
        sampled["records"] = list(program["records"])
        rng.shuffle(sampled["records"])
        reversed_sampled = dict(program)
        reversed_sampled["records"] = list(reversed(sampled["records"]))
        expanded.extend((sampled, reversed_sampled))
        permutations.extend((0, 0))
    x, _, record_ids, record_types, record_masks = encode_batch(expanded, permutations)
    generated = model.generate(
        x[:, :4], max_new_tokens=1,
        cognitive_state_input_ids=record_ids,
        cognitive_state_type_ids=record_types,
        cognitive_state_attention_mask=record_masks,
        cognitive_state_mode="cross_attention",
    )
    predictions = generated[:, 4].tolist()
    gold = [program["target"] for program in expanded]
    correct = [int(pred == target) for pred, target in zip(predictions, gold)]
    pair_equal = [
        predictions[index] == predictions[index + 1]
        for index in range(0, len(predictions), 2)
    ]
    half = len(programs)
    return {
        "depth": depth, "examples": len(expanded),
        "accuracy": sum(correct) / max(len(correct), 1),
        "sampled_order_accuracy": sum(correct[0::2]) / half,
        "reverse_order_accuracy": sum(correct[1::2]) / half,
        "record_order_invariant_rate": sum(pair_equal) / max(len(pair_equal), 1),
        "order_mismatch_count": sum(not value for value in pair_equal),
        "predictions": [
            {"query": p["query_variable"], "gold": p["target"],
             "sampled": predictions[2 * i], "reverse": predictions[2 * i + 1]}
            for i, p in enumerate(programs)
        ],
    }


def main(output_path="artifacts/context_multihop_variable_binding.json", steps=STEPS):
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        model, training = train_seed(seed, steps=steps)
        depths = [evaluate_depth(model, depth, seed=seed) for depth in EVAL_DEPTHS]
        rows.append({"seed": seed, "training": training, "depth_results": depths})
    per_depth = {
        str(depth): {
            "mean_accuracy": statistics.mean(
                row["depth_results"][depth - 1]["accuracy"] for row in rows
            ),
            "min_seed_accuracy": min(
                row["depth_results"][depth - 1]["accuracy"] for row in rows
            ),
            "min_seed_order_invariance": min(
                row["depth_results"][depth - 1]["record_order_invariant_rate"] for row in rows
            ),
        }
        for depth in EVAL_DEPTHS
    }
    gates = {
        "all_seeds_updated_parameters": all(row["training"]["initialization_changed"] for row in rows),
        "seen_depth_min_seed_accuracy_at_least_threshold": all(
            per_depth[str(depth)]["min_seed_accuracy"] >= MIN_ACCURACY
            for depth in TRAIN_DEPTHS
        ),
        "unseen_depth_min_seed_accuracy_at_least_threshold": all(
            per_depth[str(depth)]["min_seed_accuracy"] >= MIN_ACCURACY
            for depth in range(5, 9)
        ),
        "all_depths_record_order_invariant": all(
            per_depth[str(depth)]["min_seed_order_invariance"] == 1.0
            for depth in EVAL_DEPTHS
        ),
    }
    result = {
        "schema_version": 1,
        "experiment": "LCSI multi-hop variable binding with irrelevant assignment chains",
        "scope": "synthetic mechanism evidence only; not natural-language or production evidence",
        "seeds": list(SEEDS), "train_depths": list(TRAIN_DEPTHS),
        "evaluation_depths": list(EVAL_DEPTHS), "steps_per_seed": steps,
        "batch_size": BATCH_SIZE, "programs_per_depth_per_seed": EVAL_PROGRAMS_PER_DEPTH,
        "minimum_accuracy": MIN_ACCURACY, "per_depth_summary": per_depth,
        "per_seed": rows, "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "per_depth_summary": per_depth, "output": str(path),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_multihop_variable_binding.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    result = main(args.output, args.steps)
    # A completed experiment is not an accepted experiment: propagate failed
    # scientific gates to the process exit code so CI cannot report a false pass.
    raise SystemExit(0 if not result["failed_acceptance_gates"] else 1)
