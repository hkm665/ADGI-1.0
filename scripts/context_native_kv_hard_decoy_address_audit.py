"""Hard-decoy and one-sided address-corruption audit for native KV retrieval.

Hard decoys are one-factor-neighbor LHS addresses whose RHS is deliberately
set to the gold next-token for an adjacent gold query. A wrong LHS retrieval
can therefore look correct at the output-token level; per-hop address
retrieval is independently gated. Query-only and record-only symbol-specific
factor remappings are negative controls.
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
CONDITIONS = ("clean", "hard_collision_4", "hard_collision_8",
              "hard_collision_16", "hard_collision_32")
ACCURACY_THRESHOLDS = {
    "clean": 0.95,
    "hard_collision_4": 0.95,
    "hard_collision_8": 0.95,
    "hard_collision_16": 0.90,
    "hard_collision_32": 0.80,
}
PER_HOP_MINIMUM = 0.95
NEGATIVE_CONTROL_MAXIMUM = 0.50


def _hamming_one(left: int, right: int) -> bool:
    a, b = base._factor_pair(int(left)), base._factor_pair(int(right))
    return sum(x != y for x, y in zip(a, b)) == 1


def _near_neighbors(path, excluded):
    universe = tuple(base.TRAIN_IDS) + tuple(base.HELDOUT_IDS)
    excluded = set(int(x) for x in excluded)
    return tuple(sorted({
        candidate for query in path for candidate in universe
        if candidate not in excluded and _hamming_one(int(query), candidate)
    }))


def add_output_preserving_distractors(program, *, count: int, seed: int):
    """Add unique one-factor-neighbor LHS records that echo a gold next value."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    result = dict(program)
    original = [tuple(map(int, row)) for row in program["records"]]
    if count == 0:
        return result
    existing = {row[0] for row in original}
    candidates = list(_near_neighbors(program["path"], existing))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    universe = [
        int(x) for x in tuple(base.TRAIN_IDS) + tuple(base.HELDOUT_IDS)
        if int(x) not in existing and int(x) not in set(candidates)
    ]
    rng.shuffle(universe)
    near_count = min(count, len(candidates))
    selected_near = candidates[:near_count]
    selected_far = universe[:count - near_count]
    selected = selected_near + selected_far
    if len(selected) != count:
        raise ValueError(f"requested {count} unique hard decoys, only {len(selected)} available")
    operator = original[0][1] if original else 0
    decoys = []
    for lhs in selected:
        adjacent_hops = [
            hop for hop, query in enumerate(program["path"])
            if _hamming_one(int(query), lhs)
        ]
        # Every decoy echoes a gold next-token. Near neighbors echo the
        # corresponding adjacent query; far fillers echo a randomly selected
        # gold hop. This keeps output-preserving ambiguity while respecting
        # the finite 44-address inventory at shallow depths.
        hop = rng.choice(adjacent_hops) if adjacent_hops else rng.randrange(len(program["path"]))
        rhs = (
            int(program["path"][hop + 1])
            if hop + 1 < len(program["path"])
            else int(program["target"])
        )
        decoys.append((lhs, operator, rhs))
    result["hard_decoy_near_neighbor_count"] = near_count
    result["records"] = original + decoys
    if len({row[0] for row in result["records"]}) != len(result["records"]):
        raise AssertionError("all LHS addresses must remain unique")
    if result["records"][:len(original)] != original:
        raise AssertionError("gold records must remain unchanged")
    if result["path"] != program["path"] or result["target"] != program["target"]:
        raise AssertionError("gold path and target must remain unchanged")
    return result


def _encode_side(model, symbol_ids, side: str, *, mismatch_seed=None):
    prompts = base._prompt_ids(symbol_ids, side)
    if mismatch_seed is not None:
        b_base = base.QUERY_B_BASE if side == "query" else base.RECORD_B_BASE
        for index, symbol_id in enumerate(symbol_ids):
            _, b = base._factor_pair(int(symbol_id))
            # Non-zero, symbol-specific derangement; unlike a global cyclic
            # shift, there is no single shared offset that preserves a simple
            # factor-wise correspondence across all symbols.
            delta = 1 + ((int(symbol_id) * 17 + int(mismatch_seed) * 13) % 7)
            prompts[index, 3] = b_base + ((b + delta) % base.FACTOR_B_VALUES)
    hidden = model.forward_layer_range(
        model.token_embedding(prompts), layer_start=0, layer_end=1
    )["hidden_states"][:, 4]
    return hidden


@torch.no_grad()
def _evaluate(model, reader, programs, *, query_mismatch_seed=None,
              record_mismatch_seed=None):
    rows = []
    for program in programs:
        current = int(program["query_variable"])
        trace = []
        for hop in range(8):
            lhs_ids = [int(row[0]) for row in program["records"]]
            rhs_ids = torch.tensor([[int(row[2]) for row in program["records"]]], dtype=torch.long)
            query = _encode_side(
                model, [current], "query", mismatch_seed=query_mismatch_seed
            )
            keys = _encode_side(
                model, lhs_ids, "record", mismatch_seed=record_mismatch_seed
            ).unsqueeze(0)
            mask = torch.ones((1, len(lhs_ids)), dtype=torch.bool)
            logits, weights = reader(query, keys, rhs_ids, mask)
            prediction = int(logits.argmax(dim=-1).item())
            top_index = int(weights.argmax(dim=-1).item())
            expected_query = int(program["path"][hop]) if hop < len(program["path"]) else None
            expected_next = (
                int(program["path"][hop + 1])
                if hop + 1 < len(program["path"]) else int(program["target"])
            ) if hop < len(program["path"]) else None
            trace.append({
                "hop": hop + 1,
                "query_correct": current == expected_query,
                "lhs_correct": (
                    current == expected_query and lhs_ids[top_index] == expected_query
                ),
                "next_token_correct": prediction == expected_next,
            })
            current = prediction
            if current in base.CONSTANT_IDS or current not in base.SYMBOL_TO_PAIR:
                break
        rows.append({
            "correct": current == int(program["target"]),
            "hops_reached": len(trace),
            "trace": trace,
        })
    return rows


def _mean(values):
    values = list(values)
    return float(statistics.mean(values)) if values else None


def _summarize(rows, depth):
    hops = []
    for hop in range(1, depth + 1):
        reached = [row for row in rows if len(row["trace"]) >= hop]
        hops.append({
            "hop": hop,
            "coverage": len(reached) / max(len(rows), 1),
            "query_accuracy": _mean(row["trace"][hop - 1]["query_correct"] for row in reached),
            "lhs_retrieval_accuracy": _mean(row["trace"][hop - 1]["lhs_correct"] for row in reached),
            "next_token_accuracy": _mean(row["trace"][hop - 1]["next_token_correct"] for row in reached),
        })
    return {
        "accuracy": _mean(row["correct"] for row in rows),
        "execution_coverage": _mean(row["hops_reached"] >= depth for row in rows),
        "per_hop": hops,
        "paired_evaluation_count": len(rows),
    }


def run(*, steps=600, seeds=None, depths=DEPTHS, programs_per_depth=24):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    seeds = tuple(base.SEEDS if seeds is None else seeds)
    depths = tuple(int(x) for x in depths)
    if not seeds or not depths or isinstance(programs_per_depth, bool) or programs_per_depth <= 0:
        raise ValueError("seeds, depths and programs_per_depth must be positive")
    torch.set_num_threads(1)
    per_seed = []
    for seed in seeds:
        schedule, schedule_sha = base.build_schedule(seed, steps)
        mode_rows = []
        for mode in POSITIVE_MODES:
            (model, reader), training = base.train_one(seed, schedule, mode)
            model.eval()
            reader.eval()
            training["schedule_sha256"] = schedule_sha
            condition_rows = []
            control_rows = []
            for depth in depths:
                rng = random.Random(seed * 1009 + depth * 97)
                clean_programs = [
                    base.make_program(rng, depth, base.HELDOUT_IDS)
                    for _ in range(programs_per_depth)
                ]
                paired_clean = base.paired_order_programs(clean_programs, seed * 31 + depth)
                for condition in CONDITIONS:
                    if condition == "clean":
                        programs = clean_programs
                    else:
                        count = int(condition.rsplit("_", 1)[1])
                        programs = [
                            add_output_preserving_distractors(
                                p, count=count,
                                seed=seed * 1_000_003 + depth * 101 + i,
                            )
                            for i, p in enumerate(clean_programs)
                        ]
                    paired = base.paired_order_programs(programs, seed * 31 + depth)
                    rows = _evaluate(model, reader, paired)
                    condition_rows.append({
                        "condition": condition,
                        "depth": depth,
                        "program_count": len(programs),
                        **_summarize(rows, depth),
                    })
                # One-sided mismatch controls use the clean candidate set.
                for control, kwargs in (
                    ("query_side_only", {"query_mismatch_seed": seed + depth}),
                    ("record_side_only", {"record_mismatch_seed": seed + depth}),
                ):
                    rows = _evaluate(model, reader, paired_clean, **kwargs)
                    control_rows.append({
                        "control": control,
                        "depth": depth,
                        **_summarize(rows, depth),
                    })
            mode_rows.append({
                "mode": mode,
                "training": training,
                "conditions": condition_rows,
                "negative_controls": control_rows,
            })
        per_seed.append({"seed": seed, "modes": mode_rows})

    gates = {}
    for mode in POSITIVE_MODES:
        for condition, threshold in ACCURACY_THRESHOLDS.items():
            cells = [
                row["accuracy"]
                for seed_row in per_seed
                for mode_row in seed_row["modes"] if mode_row["mode"] == mode
                for row in mode_row["conditions"] if row["condition"] == condition
            ]
            gates[f"{mode}_{condition}_end_to_end_all_seed_depths"] = (
                len(cells) == len(seeds) * len(depths) and all(x >= threshold for x in cells)
            )
            for metric in ("query_accuracy", "lhs_retrieval_accuracy", "next_token_accuracy", "coverage"):
                values = [
                    hop[metric]
                    for seed_row in per_seed
                    for mode_row in seed_row["modes"] if mode_row["mode"] == mode
                    for row in mode_row["conditions"] if row["condition"] == condition
                    for hop in row["per_hop"]
                ]
                gates[f"{mode}_{condition}_{metric}_all_seed_depth_hops"] = (
                    len(values) == len(seeds) * sum(depths) and
                    all(x is not None and x >= PER_HOP_MINIMUM for x in values)
                )
        for control in ("query_side_only", "record_side_only"):
            values = [
                row["accuracy"]
                for seed_row in per_seed
                for mode_row in seed_row["modes"] if mode_row["mode"] == mode
                for row in mode_row["negative_controls"] if row["control"] == control
            ]
            gates[f"{mode}_{control}_accuracy_all_seed_depths_at_most_0.50"] = (
                len(values) == len(seeds) * len(depths) and
                all(x is not None and x <= NEGATIVE_CONTROL_MAXIMUM for x in values)
            )
    return {
        "schema_version": 1,
        "experiment": "native_kv_hard_decoy_address_audit",
        "scope": (
            "synthetic held-out factor-pair KV retrieval with output-preserving "
            "near-neighbor decoys and one-sided address corruption; not natural-language "
            "understanding or production evidence"
        ),
        "protocol": {
            "seeds": list(seeds),
            "depths": list(depths),
            "programs_per_seed_depth": programs_per_depth,
            "training_steps_per_seed": steps,
            "positive_modes": list(POSITIVE_MODES),
            "conditions": list(CONDITIONS),
            "accuracy_thresholds": ACCURACY_THRESHOLDS,
            "per_hop_minimum": PER_HOP_MINIMUM,
            "negative_control_maximum": NEGATIVE_CONTROL_MAXIMUM,
            "hard_decoy_rhs_equals_expected_next_token_for_adjacent_gold_query": True,
            "query_and_record_mismatch_are_separate": True,
            "gold_records_path_target_unchanged": True,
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
    parser.add_argument("--output", default="artifacts/native_kv_hard_decoy_address_audit.json")
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
