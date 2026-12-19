"""Paired memory-reliance ablations for the iterative learned KV executor.

The candidate is trained with the existing protocol, then evaluated with
correct memory, no memory, independently deranged RHS values, and independently
deranged LHS addresses. Corruption draws are nested within logical programs;
they are never counted as independent examples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
from pathlib import Path

import torch

from scripts import context_iterative_kv_variable_binding as iterative
from scripts.context_multihop_variable_binding_experiment import (
    EVAL_DEPTHS, EVAL_PROGRAMS_PER_DEPTH, SEEDS, make_program,
)

STEPS = iterative.STEPS
DRAWS = 4
VALUE_IDS = tuple(range(10, 22)) + tuple(iterative.CONSTANT_IDS)
VARIABLE_IDS = tuple(range(10, 22))
FAMILYWISE_ALPHA = 0.01
COMPARISON_COUNT = len(SEEDS) * len(EVAL_DEPTHS) * 3
PER_COMPARISON_ALPHA = FAMILYWISE_ALPHA / COMPARISON_COUNT


def _random_derangement(values, rng):
    """Return a seeded, bijective, no-fixed-point mapping over values."""
    values = tuple(sorted(set(int(v) for v in values)))
    if len(values) < 2:
        raise ValueError("derangement requires at least two distinct values")
    shuffled = list(values)
    for _ in range(128):
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(values, shuffled)):
            return dict(zip(values, shuffled))
    # A uniformly selected nonzero cyclic shift is a guaranteed fallback.
    shift = rng.randrange(1, len(values))
    return {value: values[(i + shift) % len(values)] for i, value in enumerate(values)}


def derange_rhs(program, *, seed):
    """Corrupt values, retaining query, LHS, operator and gold answer."""
    rng = random.Random(seed)
    mapping = _random_derangement(VALUE_IDS, rng)
    result = dict(program)
    result["records"] = [
        (int(lhs), int(operator), mapping[int(rhs)])
        for lhs, operator, rhs in program["records"]
    ]
    assert result["query_variable"] == program["query_variable"]
    assert result["target"] == program["target"]
    assert [row[0] for row in result["records"]] == [row[0] for row in program["records"]]
    assert all(a[2] != b[2] for a, b in zip(program["records"], result["records"]))
    return result, mapping


def derange_lhs(program, *, seed):
    """Corrupt addresses, retaining RHS values, query and gold answer."""
    rng = random.Random(seed)
    mapping = _random_derangement(VARIABLE_IDS, rng)
    result = dict(program)
    result["records"] = [
        (mapping[int(lhs)], int(operator), int(rhs))
        for lhs, operator, rhs in program["records"]
    ]
    assert result["query_variable"] == program["query_variable"]
    assert result["target"] == program["target"]
    assert [row[2] for row in result["records"]] == [row[2] for row in program["records"]]
    assert all(a[0] != b[0] for a, b in zip(program["records"], result["records"]))
    return result, mapping


@torch.no_grad()
def predict_without_memory(model, program):
    """Query-only readout: preserve query information but expose no records."""
    query_ids = torch.tensor([int(program["query_variable"])], dtype=torch.long)
    query_state = iterative._query_hidden(model, query_ids)
    logits = model.lm_head(model.final_norm(query_state))
    return int(logits.argmax(dim=-1).item())


@torch.no_grad()
def predict_memory_condition(model, reader, program, *, condition, seed=0):
    if condition == "correct":
        active = program
    elif condition == "rhs_deranged":
        active, _ = derange_rhs(program, seed=seed)
    elif condition == "lhs_deranged":
        active, _ = derange_lhs(program, seed=seed)
    elif condition == "no_memory":
        return predict_without_memory(model, program)
    else:
        raise ValueError(f"unknown memory condition: {condition}")

    return iterative.predict_candidate(model, reader, active)


def _exact_binomial_upper_tail(wins, trials):
    """P[X >= wins] for X~Binomial(trials, 0.5), computed exactly."""
    if trials <= 0:
        return 1.0
    return sum(math.comb(trials, k) for k in range(wins, trials + 1)) / (2 ** trials)


def _paired_memory_test(correct_predictions, corrupted_predictions, gold):
    """One-sided exact sign test over logical programs, not corruption draws."""
    if not (len(correct_predictions) == len(corrupted_predictions) == len(gold)):
        raise ValueError("paired prediction and gold lengths must match")
    wins = losses = 0
    for correct, corrupted, target in zip(correct_predictions, corrupted_predictions, gold):
        baseline_ok = correct == target
        corrupted_ok = corrupted == target
        if baseline_ok and not corrupted_ok:
            wins += 1
        elif corrupted_ok and not baseline_ok:
            losses += 1
    discordant = wins + losses
    p_value = _exact_binomial_upper_tail(wins, discordant)
    return {
        "correct_memory_only_correct": wins,
        "corrupted_memory_only_correct": losses,
        "discordant_programs": discordant,
        "one_sided_exact_sign_test_p": p_value,
        "familywise_adjusted_alpha": PER_COMPARISON_ALPHA,
        "correct_memory_significantly_better": (
            wins > losses and p_value <= PER_COMPARISON_ALPHA
        ),
    }


def run(*, steps=STEPS, seeds=SEEDS, depths=EVAL_DEPTHS,
        programs_per_depth=EVAL_PROGRAMS_PER_DEPTH, draws=DRAWS):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if not seeds or not depths or programs_per_depth <= 0 or draws <= 0:
        raise ValueError("seeds, depths, program count and draw count must be positive")
    torch.set_num_threads(1)
    per_seed = []
    for seed in seeds:
        schedule, schedule_sha = iterative.make_schedule(seed, steps)
        (model, reader), training = iterative.train_arm(seed, schedule, candidate=True)
        training["training_schedule_sha256"] = schedule_sha
        seed_programs = []
        seed_correct, seed_no_memory, seed_rhs, seed_lhs = [], [], [], []
        for depth in depths:
            rng = random.Random(seed * 1009 + depth)
            programs = [make_program(rng, depth) for _ in range(programs_per_depth)]
            gold = [int(p["target"]) for p in programs]
            correct = [
                predict_memory_condition(model, reader, p, condition="correct")
                for p in programs
            ]
            no_memory = [
                predict_memory_condition(model, reader, p, condition="no_memory")
                for p in programs
            ]
            rhs_by_draw, lhs_by_draw = [], []
            rhs_program_majority, lhs_program_majority = [], []
            for draw in range(draws):
                rhs_pred, lhs_pred = [], []
                for index, program in enumerate(programs):
                    corruption_seed = seed * 1_000_003 + depth * 10_007 + index * 101 + draw
                    rhs_pred.append(predict_memory_condition(
                        model, reader, program, condition="rhs_deranged",
                        seed=corruption_seed,
                    ))
                    lhs_pred.append(predict_memory_condition(
                        model, reader, program, condition="lhs_deranged",
                        seed=corruption_seed + 1,
                    ))
                rhs_by_draw.append(rhs_pred)
                lhs_by_draw.append(lhs_pred)
            for index in range(len(programs)):
                rhs_hits = sum(rhs_by_draw[d][index] == gold[index] for d in range(draws))
                lhs_hits = sum(lhs_by_draw[d][index] == gold[index] for d in range(draws))
                rhs_program_majority.append(int(rhs_hits > draws / 2))
                lhs_program_majority.append(int(lhs_hits > draws / 2))
            rhs_majority_predictions = [
                gold[i] if rhs_program_majority[i] else -1 for i in range(len(gold))
            ]
            lhs_majority_predictions = [
                gold[i] if lhs_program_majority[i] else -1 for i in range(len(gold))
            ]
            rhs_test = _paired_memory_test(correct, rhs_majority_predictions, gold)
            lhs_test = _paired_memory_test(correct, lhs_majority_predictions, gold)
            no_memory_test = _paired_memory_test(correct, no_memory, gold)
            row = {
                "depth": depth,
                "program_count": len(programs),
                "gold": gold,
                "correct_memory_predictions": correct,
                "correct_memory_accuracy": sum(a == b for a, b in zip(correct, gold)) / len(gold),
                "no_memory_predictions": no_memory,
                "no_memory_accuracy": sum(a == b for a, b in zip(no_memory, gold)) / len(gold),
                "no_memory_paired_test": no_memory_test,
                "rhs_derangement": {
                    "draw_count": draws,
                    "per_draw_accuracy": [
                        sum(a == b for a, b in zip(pred, gold)) / len(gold)
                        for pred in rhs_by_draw
                    ],
                    "program_majority_accuracy": sum(rhs_program_majority) / len(gold),
                    "paired_test": rhs_test,
                    "corruption_fingerprints": [
                        hashlib.sha256(json.dumps([
                            derange_rhs(programs[i], seed=seed * 1_000_003 + depth * 10_007 + i * 101 + draw)[1]
                            for i in range(len(programs))
                        ], sort_keys=True).encode()).hexdigest()
                        for draw in range(draws)
                    ],
                },
                "lhs_derangement": {
                    "draw_count": draws,
                    "per_draw_accuracy": [
                        sum(a == b for a, b in zip(pred, gold)) / len(gold)
                        for pred in lhs_by_draw
                    ],
                    "program_majority_accuracy": sum(lhs_program_majority) / len(gold),
                    "paired_test": lhs_test,
                    "corruption_fingerprints": [
                        hashlib.sha256(json.dumps([
                            derange_lhs(programs[i], seed=seed * 1_000_003 + depth * 10_007 + i * 101 + draw + 1)[1]
                            for i in range(len(programs))
                        ], sort_keys=True).encode()).hexdigest()
                        for draw in range(draws)
                    ],
                },
            }
            seed_programs.append(row)
            seed_correct.extend(correct)
            seed_no_memory.extend(no_memory)
            seed_rhs.extend(rhs_majority_predictions)
            seed_lhs.extend(lhs_majority_predictions)
        seed_gold = [
            target for row in seed_programs for target in row["gold"]
        ]
        per_seed.append({
            "seed": seed,
            "training": training,
            "depth_results": seed_programs,
            "seed_aggregate": {
                "logical_program_count": len(seed_gold),
                "correct_memory_accuracy": sum(a == b for a, b in zip(seed_correct, seed_gold)) / len(seed_gold),
                "no_memory_accuracy": sum(a == b for a, b in zip(seed_no_memory, seed_gold)) / len(seed_gold),
                "no_memory_paired_test": _paired_memory_test(seed_correct, seed_no_memory, seed_gold),
                "rhs_derangement_program_majority_accuracy": sum(a == b for a, b in zip(seed_rhs, seed_gold)) / len(seed_gold),
                "rhs_derangement_paired_test": _paired_memory_test(seed_correct, seed_rhs, seed_gold),
                "lhs_derangement_program_majority_accuracy": sum(a == b for a, b in zip(seed_lhs, seed_gold)) / len(seed_gold),
                "lhs_derangement_paired_test": _paired_memory_test(seed_correct, seed_lhs, seed_gold),
            },
        })

    accuracy_gate = all(
        row["correct_memory_accuracy"] >= iterative.MIN_ACCURACY
        for seed_row in per_seed for row in seed_row["depth_results"]
    )
    # Do not pool easier and harder depths: every seed x depth cell must
    # independently show reliance on the corresponding memory pathway.
    no_memory_gate = all(
        row["no_memory_paired_test"]["correct_memory_significantly_better"]
        for seed_row in per_seed for row in seed_row["depth_results"]
    )
    rhs_gate = all(
        row["rhs_derangement"]["paired_test"]["correct_memory_significantly_better"]
        for seed_row in per_seed for row in seed_row["depth_results"]
    )
    lhs_gate = all(
        row["lhs_derangement"]["paired_test"]["correct_memory_significantly_better"]
        for seed_row in per_seed for row in seed_row["depth_results"]
    )
    gates = {
        "correct_memory_accuracy_all_seed_depths_at_least_threshold": accuracy_gate,
        "correct_memory_beats_no_memory_all_seeds_exact_paired_test": no_memory_gate,
        "correct_memory_beats_rhs_derangement_all_seeds_exact_paired_test": rhs_gate,
        "correct_memory_beats_lhs_derangement_all_seeds_exact_paired_test": lhs_gate,
        "all_candidate_model_and_reader_parameters_update": all(
            row["training"]["changed_model_parameter_count"] > 0
            and row["training"]["changed_reader_parameter_count"] > 0
            for row in per_seed
        ),
    }
    return {
        "schema_version": 1,
        "experiment": "iterative_kv_memory_reliance_ablation",
        "scope": "synthetic mechanism evidence only; not natural-language or production evidence",
        "protocol": {
            "steps_per_seed": steps,
            "seeds": list(seeds),
            "evaluation_depths": list(depths),
            "programs_per_depth_per_seed": programs_per_depth,
            "independent_corruption_draws_per_program": draws,
            "logical_programs_are_statistical_units": True,
            "record_order_pairs_are_not_counted_as_independent": True,
            "familywise_alpha": FAMILYWISE_ALPHA,
            "comparisons_per_seed": len(depths) * 3,
            "planned_full_matrix_comparisons": len(SEEDS) * len(EVAL_DEPTHS) * 3,
            "per_comparison_alpha": PER_COMPARISON_ALPHA,
            "memory_reliance_gates_are_stratified_by_seed_and_depth": True,
            "pooled_seed_aggregates_are_descriptive_only": True,
            "conditions": ["correct_memory", "no_memory", "random_rhs_derangement", "random_lhs_derangement"],
        },
        "per_seed": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "provenance": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


def main(output_path, steps):
    result = run(steps=steps)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "failed_acceptance_gates": result["failed_acceptance_gates"],
        "per_seed_summary": [row["seed_aggregate"] for row in result["per_seed"]],
        "output": str(output),
    }, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", default="artifacts/context_iterative_kv_memory_ablation.json")
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
