"""Adversarial interference stress test for factorized native-Transformer KV addressing.

The experiment reuses the already-trained native model and changes only the
retrieval candidate set at evaluation time. It introduces one-factor-neighbor
addresses and increasing numbers of unrelated records. This is a synthetic
mechanism stress test, not natural-language evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base

POSITIVE_MODES = ("fixed_identity", "shared_learnable")
DEPTHS = (1, 2, 4, 8)
DISTRACTOR_COUNTS = (4, 8, 16, 32)
CONDITION_THRESHOLDS = {
    "clean": 0.95,
    "near_neighbor_4": 0.95,
    "mixed_8": 0.95,
    "mixed_16": 0.90,
    "mixed_32": 0.80,
}


def _hamming_one(left, right):
    a = base._factor_pair(left)
    b = base._factor_pair(right)
    return sum(x != y for x, y in zip(a, b)) == 1


def near_neighbor_ids(query_ids, *, excluded):
    universe = tuple(base.TRAIN_IDS) + tuple(base.HELDOUT_IDS)
    excluded = set(int(x) for x in excluded)
    neighbors = {
        candidate
        for query in query_ids
        for candidate in universe
        if candidate not in excluded and _hamming_one(int(query), candidate)
    }
    return tuple(sorted(neighbors))


def add_distractors(program, *, count, seed, near_first=True, near_only=False):
    """Add unique-LHS distractors; preserve all gold path records and target."""
    if count < 0:
        raise ValueError("distractor count cannot be negative")
    result = dict(program)
    original = [tuple(map(int, row)) for row in program["records"]]
    true_lhs = {row[0] for row in original}
    if count == 0:
        return result
    rng = random.Random(seed)
    neighbors = list(near_neighbor_ids(program["path"], excluded=true_lhs))
    rng.shuffle(neighbors)
    universe = [
        int(x) for x in tuple(base.TRAIN_IDS) + tuple(base.HELDOUT_IDS)
        if int(x) not in true_lhs and int(x) not in set(neighbors)
    ]
    rng.shuffle(universe)
    if near_only:
        selected = neighbors[:count]
    elif near_first:
        near_count = min(len(neighbors), max(1, count // 2))
        far_count = count - near_count
        selected = neighbors[:near_count] + universe[:far_count]
        if len(selected) < count:
            remaining = count - len(selected)
            selected.extend(neighbors[near_count:near_count + remaining])
    else:
        selected = universe[:count]
    if len(selected) != count:
        raise ValueError(f"requested {count} unique distractors, only {len(selected)} available")
    value_pool = tuple(base.TRAIN_IDS) + tuple(base.HELDOUT_IDS) + tuple(base.CONSTANT_IDS)
    operator = original[0][1] if original else 0
    decoys = []
    for lhs in selected:
        rhs_choices = [value for value in value_pool if value != int(program["target"])]
        rhs = rng.choice(rhs_choices)
        decoys.append((lhs, operator, rhs))
    result["records"] = original + decoys
    if len({row[0] for row in result["records"]}) != len(result["records"]):
        raise AssertionError("distractor LHS addresses must be unique")
    if result["path"] != program["path"] or result["target"] != program["target"]:
        raise AssertionError("distractors must not alter gold execution")
    if original != result["records"][:len(original)]:
        raise AssertionError("all gold records must remain unchanged")
    return result


@torch.no_grad()
def _evaluate_detailed(model, reader, programs):
    rows = []
    for program in programs:
        current = int(program["query_variable"])
        trace = []
        for hop in range(8):
            lhs_ids = [int(row[0]) for row in program["records"]]
            rhs_ids = torch.tensor([[int(row[2]) for row in program["records"]]], dtype=torch.long)
            query = base._encode_side(model, [current], "query")
            keys = base._encode_side(model, lhs_ids, "record").unsqueeze(0)
            mask = torch.ones((1, len(lhs_ids)), dtype=torch.bool)
            logits, weights = reader(query, keys, rhs_ids, mask)
            prediction = int(logits.argmax(dim=-1).item())
            ordered = torch.sort(weights[0], descending=True).values
            margin = float(ordered[0] - ordered[1]) if len(ordered) > 1 else float(ordered[0])
            top_index = int(weights.argmax(dim=-1).item())
            expected_query = int(program["path"][hop]) if hop < len(program["path"]) else None
            expected_next = (
                int(program["path"][hop + 1])
                if hop + 1 < len(program["path"]) else int(program["target"])
            ) if hop < len(program["path"]) else None
            trace.append({
                "hop": hop + 1,
                "query": current,
                "expected_query": expected_query,
                "query_correct": current == expected_query,
                "top1_lhs": lhs_ids[top_index],
                "lhs_correct": current == expected_query and lhs_ids[top_index] == expected_query,
                "prediction": prediction,
                "expected_next": expected_next,
                "next_token_correct": prediction == expected_next,
                "attention_top1_margin": margin,
                "candidate_count": len(lhs_ids),
            })
            current = prediction
            if current in base.CONSTANT_IDS or current not in base.SYMBOL_TO_PAIR:
                break
        first_error = next((
            row["hop"] for row in trace
            if not row["query_correct"] or not row["next_token_correct"]
        ), None)
        rows.append({
            "prediction": current,
            "gold": int(program["target"]),
            "correct": current == int(program["target"]),
            "hops_reached": len(trace),
            "first_error_hop": first_error,
            "trace": trace,
        })
    return rows


def _mean(values):
    materialized = list(values)
    return float(statistics.mean(materialized)) if materialized else None


def _condition_programs(seed, depth, count, condition):
    rng = random.Random(seed * 1009 + depth * 97 + count * 13)
    programs = [
        base.make_program(rng, depth, base.HELDOUT_IDS)
        for _ in range(count)
    ]
    if condition == "clean":
        return programs
    if condition == "near_neighbor_4":
        return [
            add_distractors(
                p, count=4, seed=seed * 1_000_003 + depth * 101 + i,
                near_only=True,
            )
            for i, p in enumerate(programs)
        ]
    requested = int(condition.split("_")[1])
    return [
        add_distractors(
            p, count=requested, seed=seed * 1_000_003 + depth * 101 + i,
            near_first=True,
        )
        for i, p in enumerate(programs)
    ]


def run(*, steps=600, seeds=None, depths=DEPTHS, programs_per_depth=24):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    seeds = tuple(base.SEEDS if seeds is None else seeds)
    depths = tuple(int(d) for d in depths)
    if not seeds or not depths or programs_per_depth <= 0:
        raise ValueError("seeds, depths and programs_per_depth must be positive")
    torch.set_num_threads(1)
    per_seed = []
    conditions = ("clean", "near_neighbor_4", "mixed_8", "mixed_16", "mixed_32")
    for seed in seeds:
        schedule, schedule_sha = base.build_schedule(seed, steps)
        mode_rows = []
        for mode in POSITIVE_MODES:
            (model, reader), training = base.train_one(seed, schedule, mode)
            training["schedule_sha256"] = schedule_sha
            condition_rows = []
            for condition in conditions:
                depth_rows = []
                for depth in depths:
                    programs = _condition_programs(seed, depth, programs_per_depth, condition)
                    paired = base.paired_order_programs(programs, seed * 31 + depth)
                    rows = _evaluate_detailed(model, reader, paired)
                    hops = [hop for row in rows for hop in row["trace"]]
                    depth_rows.append({
                        "depth": depth,
                        "program_count": len(programs),
                        "paired_evaluation_count": len(rows),
                        "accuracy": _mean(row["correct"] for row in rows),
                        "execution_coverage": _mean(
                            row["hops_reached"] >= depth for row in rows
                        ),
                        "first_error_hop_mean": _mean(
                            row["first_error_hop"] for row in rows
                            if row["first_error_hop"] is not None
                        ),
                        "attention_margin_mean": _mean(
                            hop["attention_top1_margin"] for hop in hops
                        ),
                        "attention_margin_min": min(
                            (hop["attention_top1_margin"] for hop in hops), default=None
                        ),
                        "per_hop": [
                            {
                                "hop": hop,
                                "query_accuracy": _mean(
                                    row["trace"][hop - 1]["query_correct"]
                                    for row in rows if len(row["trace"]) >= hop
                                ),
                                "lhs_retrieval_accuracy": _mean(
                                    row["trace"][hop - 1]["lhs_correct"]
                                    for row in rows if len(row["trace"]) >= hop
                                ),
                                "next_token_accuracy": _mean(
                                    row["trace"][hop - 1]["next_token_correct"]
                                    for row in rows if len(row["trace"]) >= hop
                                ),
                                "coverage": sum(len(row["trace"]) >= hop for row in rows) / len(rows),
                            }
                            for hop in range(1, depth + 1)
                        ],
                    })
                condition_rows.append({"condition": condition, "depths": depth_rows})
            mode_rows.append({
                "mode": mode,
                "training": training,
                "conditions": condition_rows,
            })
        per_seed.append({"seed": seed, "modes": mode_rows})

    gates = {}
    for mode in POSITIVE_MODES:
        mi = POSITIVE_MODES.index(mode)
        for condition, threshold in CONDITION_THRESHOLDS.items():
            condition_ok = []
            for seed_row in per_seed:
                rows = seed_row["modes"][mi]["conditions"]
                selected = next(row for row in rows if row["condition"] == condition)
                condition_ok.extend(
                    depth_row["accuracy"] >= threshold for depth_row in selected["depths"]
                )
            gates[f"{mode}_{condition}_all_seed_depths_at_least_{threshold:.2f}"] = all(condition_ok)
    return {
        "schema_version": 1,
        "experiment": "native_kv_adversarial_address_interference",
        "scope": (
            "synthetic held-out factor-pair KV retrieval under near-neighbor and distractor "
            "interference; not natural-language understanding or production evidence"
        ),
        "protocol": {
            "seeds": list(seeds),
            "depths": list(depths),
            "programs_per_seed_depth": programs_per_depth,
            "training_steps_per_seed": steps,
            "positive_modes": list(POSITIVE_MODES),
            "conditions": list(conditions),
            "condition_thresholds": CONDITION_THRESHOLDS,
            "near_neighbor_definition": "Hamming distance exactly one over the two factor values",
            "distractor_lhs_unique": True,
            "gold_records_and_targets_unchanged": True,
            "evaluation_only_distractors": True,
            "paired_record_order": True,
        },
        "seeds": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
    }


def main(output_path, steps):
    result = run(steps=steps)
    result["runtime"] = {
        "torch_version": torch.__version__,
        "python_version": __import__("platform").python_version(),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", default="artifacts/native_kv_adversarial_address_interference.json")
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
