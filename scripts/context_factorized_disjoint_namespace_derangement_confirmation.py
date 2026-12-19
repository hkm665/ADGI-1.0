"""Confirm factorized Q/K address transfer with per-program B-factor derangements.

Reuses the original paired training protocol and model arms without modifying
that experiment. It increases independent evaluation programs from 24 to 96
per seed/depth, retains the original 0.95 positive gate, and replaces the
single global B-factor shift as the primary negative control with an
independent per-program, per-A-group B-factor derangement.

The paired record-order variant is a structural probe, not an independent
statistical sample. Negative-control binomial tests use only the first order
for each independent program and aggregate 8 depths per seed/mode/split.
Synthetic mechanism evidence only; not natural-language generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
from pathlib import Path

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base


ORIGINAL_EVAL_PROGRAMS_PER_DEPTH = base.EVAL_PROGRAMS_PER_DEPTH
EVAL_PROGRAMS_PER_DEPTH = 96
FAMILYWISE_ALPHA = 0.01
NEGATIVE_CONTROL_NULL = 0.50
CORRUPTION_DRAWS_PER_PROGRAM = 1

_CURRENT_SEED = None
_CURRENT_MODE = None
_CURRENT_CONTROL = "global_shift"
_CURRENT_DERANGEMENT = None
_DERANGEMENT_STATS = {}

_ORIGINAL_PROMPT_IDS = base._prompt_ids
_ORIGINAL_PREDICT = base._predict
_ORIGINAL_EVALUATE = base._evaluate
_ORIGINAL_TRAIN_ONE = base.train_one


def _canonical_program(program):
    return {
        "query_variable": int(program["query_variable"]),
        "target": int(program["target"]),
        "path": [int(x) for x in program["path"]],
        "records": sorted(
            [[int(row[0]), int(row[1]), int(row[2])] for row in program["records"]]
        ),
    }


def program_batch_key(programs):
    payload = json.dumps(
        [_canonical_program(program) for program in programs],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_record_b_derangement(program, *, seed, mode):
    """Return a bijective, no-fixed-point B-factor map independently per A."""
    canonical = _canonical_program(program)
    payload = json.dumps(
        {"seed": int(seed), "mode": str(mode), "program": canonical},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    local_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    rng = random.Random(local_seed)
    mapping = {}
    for a in range(base.FACTOR_A_VALUES):
        values = list(range(base.FACTOR_B_VALUES))
        while True:
            rng.shuffle(values)
            if all(old != new for old, new in enumerate(values)):
                break
        for old_b, new_b in enumerate(values):
            mapping[(a, old_b)] = new_b
    return mapping


def prompt_ids_with_derangement(symbol_ids, side, derangement):
    """Encode query normally and remap record-side B factors only."""
    if side not in {"query", "record"}:
        raise ValueError("side must be query or record")
    role = base.QUERY_ROLE_ID if side == "query" else base.RECORD_ROLE_ID
    a_base = base.QUERY_A_BASE if side == "query" else base.RECORD_A_BASE
    b_base = base.QUERY_B_BASE if side == "query" else base.RECORD_B_BASE
    rows = []
    for raw_id in symbol_ids:
        a, b = base._factor_pair(int(raw_id))
        if side == "record":
            b = derangement[(a, b)]
        rows.append([base.BOS_ID, role, a_base + a, b_base + b, base.SEP_ID])
    return torch.tensor(rows, dtype=torch.long)


def exact_binomial_lower_tail(successes: int, trials: int) -> float:
    """Exact P[X <= successes] for X~Binomial(trials, 0.5), stable in log space."""
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("invalid binomial counts")
    # The complete lower tail is the entire sample space; return the exact
    # mathematical boundary instead of a floating-point approximation below 1.
    if successes == trials:
        return 1.0
    logs = [
        math.lgamma(trials + 1)
        - math.lgamma(k + 1)
        - math.lgamma(trials - k + 1)
        - trials * math.log(2.0)
        for k in range(successes + 1)
    ]
    peak = max(logs)
    return min(1.0, math.exp(peak) * math.fsum(math.exp(x - peak) for x in logs))


def _patched_prompt_ids(symbol_ids, side, *, shift_record_b=0):
    global _CURRENT_DERANGEMENT
    if (
        side == "record"
        and shift_record_b == 1
        and _CURRENT_CONTROL == "derangement"
    ):
        if _CURRENT_DERANGEMENT is None:
            raise RuntimeError("record-side derangement was not initialized")
        return prompt_ids_with_derangement(
            symbol_ids, side, _CURRENT_DERANGEMENT
        )
    return _ORIGINAL_PROMPT_IDS(
        symbol_ids, side, shift_record_b=shift_record_b
    )


def _patched_predict(model, reader, program, *, shift_record_b=0):
    global _CURRENT_DERANGEMENT
    if shift_record_b != 1 or _CURRENT_CONTROL != "derangement":
        return _ORIGINAL_PREDICT(
            model, reader, program, shift_record_b=shift_record_b
        )
    previous = _CURRENT_DERANGEMENT
    _CURRENT_DERANGEMENT = make_record_b_derangement(
        program, seed=_CURRENT_SEED, mode=_CURRENT_MODE
    )
    try:
        return _ORIGINAL_PREDICT(
            model, reader, program, shift_record_b=1
        )
    finally:
        _CURRENT_DERANGEMENT = previous


def _order_metrics(rows):
    first_order = rows[::2]
    invariant = (
        sum(
            rows[i]["prediction"] == rows[i + 1]["prediction"]
            for i in range(0, len(rows), 2)
        )
        / max(len(first_order), 1)
    )
    return {
        "first_order_correct": sum(row["correct"] for row in first_order),
        "independent_programs": len(first_order),
        "first_order_accuracy": (
            sum(row["correct"] for row in first_order) / max(len(first_order), 1)
        ),
        "paired_order_invariance": invariant,
        "both_orders_accuracy": (
            sum(row["correct"] for row in rows) / max(len(rows), 1)
        ),
    }


def _patched_evaluate(model, reader, programs, *, shift_record_b=0):
    global _CURRENT_CONTROL, _CURRENT_DERANGEMENT
    if shift_record_b != 1:
        return _ORIGINAL_EVALUATE(
            model, reader, programs, shift_record_b=shift_record_b
        )

    _CURRENT_DERANGEMENT = None
    _CURRENT_CONTROL = "global_shift"
    global_rows = _ORIGINAL_EVALUATE(
        model, reader, programs, shift_record_b=1
    )

    _CURRENT_DERANGEMENT = None
    _CURRENT_CONTROL = "derangement"
    deranged_rows = _ORIGINAL_EVALUATE(
        model, reader, programs, shift_record_b=1
    )

    global_metrics = _order_metrics(global_rows)
    derangement_metrics = _order_metrics(deranged_rows)
    key = (
        int(_CURRENT_SEED),
        str(_CURRENT_MODE),
        program_batch_key(programs),
    )
    _DERANGEMENT_STATS[key] = {
        "global_shift": global_metrics,
        "derangement": derangement_metrics,
    }
    _CURRENT_DERANGEMENT = None
    _CURRENT_CONTROL = "global_shift"
    return deranged_rows


def _patched_train_one(seed, schedule, mode):
    global _CURRENT_SEED, _CURRENT_MODE, _CURRENT_CONTROL
    _CURRENT_SEED = int(seed)
    _CURRENT_MODE = str(mode)
    _CURRENT_CONTROL = "global_shift"
    return _ORIGINAL_TRAIN_ONE(seed, schedule, mode)


def _install_patches():
    base.EVAL_PROGRAMS_PER_DEPTH = EVAL_PROGRAMS_PER_DEPTH
    base._prompt_ids = _patched_prompt_ids
    base._predict = _patched_predict
    base._evaluate = _patched_evaluate
    base.train_one = _patched_train_one


def _restore_patches():
    base._prompt_ids = _ORIGINAL_PROMPT_IDS
    base._predict = _ORIGINAL_PREDICT
    base._evaluate = _ORIGINAL_EVALUATE
    base.train_one = _ORIGINAL_TRAIN_ONE


def _enrich_result(result):
    alpha = FAMILYWISE_ALPHA / (
        len(base.SEEDS) * len(base.MODES_UNDER_TEST) * 2
    )
    summaries = []
    gates = {
        name: passed
        for name, passed in result["acceptance_gates"].items()
        if "record_factor_shift_negative_control" not in name
    }

    for seed_row in result["seeds"]:
        seed = int(seed_row["seed"])
        for mode_index, mode_name in enumerate(base.MODES_UNDER_TEST):
            mode_row = seed_row["modes"][mode_index]
            for split_index, split_row in enumerate(mode_row["splits"]):
                split_name = split_row["split"]
                ids = (
                    base.EVAL_SEEN_IDS
                    if split_name == "seen"
                    else base.HELDOUT_IDS
                )
                total_correct = 0
                total_programs = 0
                global_correct = 0
                global_programs = 0
                all_order_invariant = True

                for depth_row in split_row["depths"]:
                    depth = int(depth_row["depth"])
                    eval_seed = seed * 1009 + depth + (
                        0 if split_name == "seen" else 90001
                    )
                    rng = random.Random(eval_seed)
                    programs = [
                        base.make_program(rng, depth, ids)
                        for _ in range(EVAL_PROGRAMS_PER_DEPTH)
                    ]
                    expanded = base.paired_order_programs(
                        programs, seed * 13 + depth
                    )
                    key = (seed, mode_name, program_batch_key(expanded))
                    stats = _DERANGEMENT_STATS[key]
                    der = stats["derangement"]
                    shifted = stats["global_shift"]

                    depth_row["record_factor_derangement_accuracy"] = (
                        der["first_order_accuracy"]
                    )
                    depth_row["record_factor_derangement_examples"] = (
                        der["independent_programs"]
                    )
                    depth_row["record_factor_derangement_order_invariance"] = (
                        der["paired_order_invariance"]
                    )
                    depth_row["record_factor_derangement_accuracy_both_orders"] = (
                        der["both_orders_accuracy"]
                    )
                    depth_row["record_factor_global_shift_accuracy"] = (
                        shifted["first_order_accuracy"]
                    )
                    depth_row["record_factor_global_shift_order_invariance"] = (
                        shifted["paired_order_invariance"]
                    )
                    depth_row.pop("record_factor_shift_accuracy", None)

                    total_correct += der["first_order_correct"]
                    total_programs += der["independent_programs"]
                    global_correct += shifted["first_order_correct"]
                    global_programs += shifted["independent_programs"]
                    all_order_invariant = all_order_invariant and (
                        der["paired_order_invariance"] == 1.0
                    )

                p_value = exact_binomial_lower_tail(
                    total_correct, total_programs
                )
                gate_name = (
                    f"{mode_name}_{split_name}_"
                    "record_factor_derangement_significantly_below_half"
                )
                gates[gate_name] = p_value <= alpha
                order_gate = (
                    f"{mode_name}_{split_name}_"
                    "record_factor_derangement_order_invariant"
                )
                gates[order_gate] = all_order_invariant

                summaries.append({
                    "seed": seed,
                    "mode": mode_name,
                    "split": split_name,
                    "derangement_correct": total_correct,
                    "independent_programs": total_programs,
                    "derangement_accuracy": total_correct / total_programs,
                    "global_shift_correct": global_correct,
                    "global_shift_programs": global_programs,
                    "global_shift_accuracy": global_correct / global_programs,
                    "exact_one_sided_binomial_p_value_vs_half": p_value,
                    "bonferroni_alpha": alpha,
                    "derangement_order_invariant": all_order_invariant,
                })

    result["acceptance_gates"] = gates
    result["failed_acceptance_gates"] = [
        name for name, passed in gates.items() if not passed
    ]
    result["experiment"] = (
        "factorized_disjoint_namespace_native_kv_per_program_derangement_confirmation"
    )
    result["scope"] = (
        "synthetic native-Transformer factor-address transfer; "
        "not natural-language generalization"
    )
    result["evaluation_protocol"] = {
        "independent_programs_per_seed_depth": EVAL_PROGRAMS_PER_DEPTH,
        "depths": list(base.EVAL_DEPTHS),
        "record_order_variants_per_program": 2,
        "record_order_is_structural_not_an_independent_statistical_sample": True,
        "positive_accuracy_threshold_unchanged": base.MIN_ACCURACY,
    }
    result["negative_control_protocol"] = {
        "intervention": (
            "for each independent program, independently derange the eight "
            "B-factor values within each A-factor group on record-side prompts; "
            "query-side prompts remain unchanged"
        ),
        "no_fixed_points": True,
        "bijection_within_each_A_group": True,
        "independent_program_corruption_draws": True,
        "draws_per_program": CORRUPTION_DRAWS_PER_PROGRAM,
        "null_hypothesis": "negative-control accuracy >= 0.50",
        "test": "exact one-sided binomial lower-tail",
        "familywise_alpha": FAMILYWISE_ALPHA,
        "number_of_seed_mode_split_tests": (
            len(base.SEEDS) * len(base.MODES_UNDER_TEST) * 2
        ),
        "per_test_bonferroni_alpha": alpha,
        "statistical_unit": (
            "one generated program; the paired second record order is excluded "
            "from the binomial denominator"
        ),
    }
    result["negative_control_summary"] = summaries
    result["runtime"] = {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
    }
    result["source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return result


def run(steps=600):
    _DERANGEMENT_STATS.clear()
    _install_patches()
    try:
        result = base.run(steps=steps)
        return _enrich_result(result)
    finally:
        _restore_patches()


def main(output_path, steps):
    result = run(steps=steps)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument(
        "--output",
        default="artifacts/context_factorized_disjoint_namespace_derangement_confirmation.json",
    )
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
