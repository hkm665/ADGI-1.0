"""Paired v2 confirmation of factorized KV addressing with direct value corruption.

The v1 record-factor shift remains a reported diagnostic.  The primary negative
control in v2 is a no-fixed-point permutation of every RHS value while query,
LHS addresses, and gold answers remain unchanged.  Primary acceptance applies
to fixed-identity and shared-learnable readers; independent Q/K is an ablation
arm, not a positive acceptance candidate.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
from pathlib import Path

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base

POSITIVE_MODES = ("fixed_identity", "shared_learnable")
DIAGNOSTIC_MODES = ("independent_orthogonal",)
ALL_MODES = POSITIVE_MODES + DIAGNOSTIC_MODES


def _value_derangement_map(variable_ids):
    variables = tuple(sorted(int(value) for value in variable_ids))
    constants = tuple(int(value) for value in base.CONSTANT_IDS)
    if len(variables) < 2 or len(constants) < 2:
        raise ValueError("variable and constant inventories must each contain at least two IDs")
    mapping = {
        value: variables[(index + 1) % len(variables)]
        for index, value in enumerate(variables)
    }
    mapping.update({
        value: constants[(index + 1) % len(constants)]
        for index, value in enumerate(constants)
    })
    if set(mapping) != set(mapping.values()):
        raise AssertionError("RHS derangement must be a bijection over the complete value inventory")
    if any(source == target for source, target in mapping.items()):
        raise AssertionError("RHS derangement must not contain fixed points")
    return mapping


def _derange_record_values(program):
    """Change every RHS value but preserve query, LHS addresses, operators and gold."""
    variable_ids = tuple(sorted({int(record[0]) for record in program["records"]}))
    mapping = _value_derangement_map(variable_ids)
    transformed = []
    for lhs, operator, rhs in program["records"]:
        if int(rhs) not in mapping:
            raise ValueError(f"RHS value {rhs} is outside the variable/constant inventory")
        new_rhs = mapping[int(rhs)]
        if new_rhs == int(rhs):
            raise AssertionError("RHS derangement unexpectedly retained a value")
        transformed.append((int(lhs), int(operator), new_rhs))
    result = dict(program)
    result["records"] = transformed
    if result["query_variable"] != program["query_variable"]:
        raise AssertionError("query must remain unchanged in value corruption")
    if result["target"] != program["target"]:
        raise AssertionError("gold answer must remain unchanged in value corruption")
    if [r[0] for r in transformed] != [r[0] for r in program["records"]]:
        raise AssertionError("LHS address order must remain unchanged")
    return result


@torch.no_grad()
def _evaluate_value_derangement(model, reader, programs):
    rows = []
    for program in programs:
        corrupted = _derange_record_values(program)
        prediction, trace = base._predict(model, reader, corrupted)
        rows.append({
            "correct": prediction == program["target"],
            "prediction": prediction,
            "gold": program["target"],
            "hops_reached": len(trace),
        })
    return rows


def _mean(values):
    return float(statistics.mean(values)) if values else None


def run(steps: int = 600):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    per_seed = []
    for seed in base.SEEDS:
        schedule, schedule_sha = base.build_schedule(seed, steps)
        mode_rows = []
        for mode in ALL_MODES:
            (model, reader), training = base.train_one(seed, schedule, mode)
            training["schedule_sha256"] = schedule_sha
            split_rows = []
            for split, ids in (("seen", base.EVAL_SEEN_IDS), ("unseen", base.HELDOUT_IDS)):
                depth_rows = []
                for depth in base.EVAL_DEPTHS:
                    eval_seed = seed * 1009 + depth + (0 if split == "seen" else 90001)
                    rng = random.Random(eval_seed)
                    programs = [
                        base.make_program(rng, depth, ids)
                        for _ in range(base.EVAL_PROGRAMS_PER_DEPTH)
                    ]
                    expanded = base.paired_order_programs(programs, seed * 13 + depth)
                    normal = base._evaluate(model, reader, expanded)
                    factor_shift = base._evaluate(model, reader, expanded, shift_record_b=1)
                    value_deranged = _evaluate_value_derangement(model, reader, expanded)
                    per_hop = []
                    for hop in range(depth):
                        reached = [row for row in normal if hop < row["hops_reached"]]
                        per_hop.append({
                            "hop": hop + 1,
                            "hops_reached": len(reached),
                            "total_examples": len(normal),
                            "hop_execution_rate": len(reached) / max(len(normal), 1),
                            "query_identity_accuracy": _mean(
                                row["per_hop_query_identity"][hop] for row in reached
                            ) if reached else None,
                            "record_lhs_accuracy": _mean(
                                row["per_hop_lhs_hit"][hop] for row in reached
                            ) if reached else None,
                            "next_token_accuracy": _mean(
                                row["per_hop_token_correct"][hop] for row in reached
                            ) if reached else None,
                        })
                    depth_rows.append({
                        "depth": depth,
                        "evaluation_seed": eval_seed,
                        "accuracy": _mean(row["correct"] for row in normal),
                        "record_factor_shift_accuracy": _mean(
                            row["correct"] for row in factor_shift
                        ),
                        "record_value_derangement_accuracy": _mean(
                            row["correct"] for row in value_deranged
                        ),
                        "record_value_derangement_order_invariance": _mean(
                            value_deranged[i]["prediction"] == value_deranged[i + 1]["prediction"]
                            for i in range(0, len(value_deranged), 2)
                        ),
                        "order_invariance": _mean(
                            normal[i]["prediction"] == normal[i + 1]["prediction"]
                            for i in range(0, len(normal), 2)
                        ),
                        "per_hop": per_hop,
                    })
                split_rows.append({"split": split, "depths": depth_rows})
            mode_rows.append({"training": training, "splits": split_rows})
        per_seed.append({"seed": seed, "modes": mode_rows})

    query_prompt_tokens = set(
        base._prompt_ids(base.TRAIN_IDS + base.HELDOUT_IDS, "query").reshape(-1).tolist()
    )
    record_prompt_tokens = set(
        base._prompt_ids(base.TRAIN_IDS + base.HELDOUT_IDS, "record").reshape(-1).tolist()
    )
    semantic_symbol_ids = set(base.TRAIN_IDS + base.HELDOUT_IDS)
    gates = {
        "all_factor_values_seen_in_training": (
            all(any(a == value for a, _ in base.TRAIN_PAIRS) for value in range(base.FACTOR_A_VALUES))
            and all(any(b == value for _, b in base.TRAIN_PAIRS) for value in range(base.FACTOR_B_VALUES))
        ),
        "query_record_attribute_token_namespaces_disjoint": (
            query_prompt_tokens - {base.BOS_ID, base.QUERY_ROLE_ID, base.SEP_ID}
        ).isdisjoint(
            record_prompt_tokens - {base.BOS_ID, base.RECORD_ROLE_ID, base.SEP_ID}
        ),
        "semantic_symbol_ids_absent_from_actual_address_prompts": (
            semantic_symbol_ids.isdisjoint(query_prompt_tokens | record_prompt_tokens)
        ),
    }
    for mode in POSITIVE_MODES:
        mi = ALL_MODES.index(mode)
        gates[f"{mode}_training_probe_accuracy_all_seeds"] = all(
            seed_row["modes"][mi]["training"]["training_probe_accuracy"] >= base.MIN_ACCURACY
            for seed_row in per_seed
        )
        for si, split in enumerate(("seen", "unseen")):
            depth_rows = [
                seed_row["modes"][mi]["splits"][si]["depths"]
                for seed_row in per_seed
            ]
            gates[f"{mode}_{split}_accuracy_all_seed_depths"] = all(
                row["accuracy"] >= base.MIN_ACCURACY
                for seed_rows in depth_rows for row in seed_rows
            )
            gates[f"{mode}_{split}_execution_coverage_all_seed_depths"] = all(
                hop["hop_execution_rate"] >= base.MIN_ACCURACY
                for seed_rows in depth_rows for row in seed_rows for hop in row["per_hop"]
            )
            gates[f"{mode}_{split}_per_hop_accuracy_all_seed_depths"] = all(
                hop["hops_reached"] > 0
                and hop["query_identity_accuracy"] is not None
                and hop["query_identity_accuracy"] >= base.MIN_ACCURACY
                and hop["record_lhs_accuracy"] >= base.MIN_ACCURACY
                and hop["next_token_accuracy"] >= base.MIN_ACCURACY
                for seed_rows in depth_rows for row in seed_rows for hop in row["per_hop"]
            )
            gates[f"{mode}_{split}_record_value_derangement_negative_control"] = all(
                row["record_value_derangement_accuracy"] <= 0.50
                for seed_rows in depth_rows for row in seed_rows
            )
            gates[f"{mode}_{split}_record_value_derangement_order_invariance"] = all(
                row["record_value_derangement_order_invariance"] == 1.0
                for seed_rows in depth_rows for row in seed_rows
            )
            gates[f"{mode}_{split}_candidate_order_invariance"] = all(
                row["order_invariance"] == 1.0
                for seed_rows in depth_rows for row in seed_rows
            )

    failed = [name for name, passed in gates.items() if not passed]
    return {
        "schema_version": 2,
        "experiment": "factorized_disjoint_namespace_native_kv_value_derangement_confirmation",
        "scope": (
            "paired synthetic native-Transformer iterative KV address transfer; "
            "not natural-language generalization or production evidence"
        ),
        "protocol": {
            "positive_acceptance_modes": list(POSITIVE_MODES),
            "diagnostic_ablation_modes": list(DIAGNOSTIC_MODES),
            "steps_per_seed": steps,
            "seeds": list(base.SEEDS),
            "evaluation_depths": list(base.EVAL_DEPTHS),
            "programs_per_depth_per_seed": base.EVAL_PROGRAMS_PER_DEPTH,
            "record_factor_shift_control": (
                "Retained as a secondary diagnostic only; v1 showed occasional accuracy >0.50 "
                "under a global cyclic B-factor shift, so v2 does not treat it as the primary "
                "negative control."
            ),
            "record_value_derangement_control": (
                "Apply a bijective no-fixed-point permutation separately over all variable IDs "
                "and constant IDs on RHS values only. Keep query, LHS addresses, operators, and "
                "gold target unchanged. Require per-seed/per-depth accuracy <=0.50."
            ),
        },
        "factor_split": {
            "factor_a_values": base.FACTOR_A_VALUES,
            "factor_b_values": base.FACTOR_B_VALUES,
            "train_symbol_count": len(base.TRAIN_IDS),
            "heldout_symbol_count": len(base.HELDOUT_IDS),
            "train_pairs": [list(x) for x in base.TRAIN_PAIRS],
            "heldout_pairs": [list(x) for x in base.HELDOUT_PAIRS],
        },
        "seeds": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": failed,
        "interpretation": (
            "Accept the shared/fixed address mechanisms only when every positive mode meets "
            "all per-seed, per-depth accuracy, execution, hop, order and RHS-derangement gates. "
            "Independent Q/K is retained as a diagnostic ablation and is not a positive candidate."
        ),
    }


def main(output_path: str, steps: int):
    result = run(steps)
    result["runtime"] = {
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument(
        "--output",
        default="artifacts/context_factorized_disjoint_namespace_native_kv_v2.json",
    )
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
