"""Balanced, injective-RHS v2 for one-sided native KV address controls.

The test preserves the trained address encoder/reader and the held-out LHS
inventory, but replaces each program's RHS values with a per-program random
injective codebook. The query's gold LHS receives one randomly selected code;
all other LHS records receive distinct codes. Thus a query/address-free
RHS-frequency or RHS-mode strategy has no repeated-value advantage.

This is a synthetic mechanism experiment, not natural-language evidence.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import context_factorized_disjoint_namespace_native_kv as base
from context_unseen_symbol_kv_binding import VOCAB_SIZE

MODES = ("fixed_identity", "shared_learnable")
DEPTH = 1
PROGRAMS_PER_SEED = 96
PAIRED_COUNT = PROGRAMS_PER_SEED * 2
NEGATIVE_MAX = 0.20
BASELINE_MAX = 0.20
POSITIVE_MIN = 0.95
CODE_POOL = tuple(range(VOCAB_SIZE))


def _mode(values):
    counts = collections.Counter(int(x) for x in values)
    return min(counts, key=lambda x: (-counts[x], x))


def _build_mismatch_address_map(mismatch_seed):
    """Injectively remap both factors outside the entire held-out address set.

    Changing only B is insufficient when the held-out inventory is a perfect
    matching: A alone can identify the candidate. Every mapped address must
    therefore change both A and B, remain outside the held-out inventory, and
    be unique across all held-out symbols.
    """
    rng = random.Random(int(mismatch_seed))
    heldout_symbols = tuple(int(x) for x in base.HELDOUT_IDS)
    heldout_pairs = {tuple(map(int, pair)) for pair in base.HELDOUT_PAIRS}
    all_pairs = [
        (a, b)
        for a in range(base.FACTOR_A_VALUES)
        for b in range(base.FACTOR_B_VALUES)
    ]
    candidates = {}
    for symbol_id in heldout_symbols:
        original_a, original_b = base._factor_pair(symbol_id)
        choices = [
            pair for pair in all_pairs
            if pair not in heldout_pairs
            and pair[0] != original_a
            and pair[1] != original_b
        ]
        rng.shuffle(choices)
        candidates[symbol_id] = choices

    # Small deterministic backtracking assignment guarantees a complete
    # matching rather than relying on a collision-prone independent draw.
    order = sorted(heldout_symbols, key=lambda symbol: len(candidates[symbol]))
    mapping = {}
    used = set()

    def assign(index):
        if index == len(order):
            return True
        symbol_id = order[index]
        for pair in candidates[symbol_id]:
            if pair in used:
                continue
            mapping[symbol_id] = pair
            used.add(pair)
            if assign(index + 1):
                return True
            used.remove(pair)
            del mapping[symbol_id]
        return False

    if not assign(0):
        raise ValueError("no injective full-address mismatch assignment exists")

    mapped_pairs = list(mapping.values())
    if len(set(mapped_pairs)) != len(mapped_pairs):
        raise AssertionError("full-address mismatch transform is not injective")
    if any(pair in heldout_pairs for pair in mapped_pairs):
        raise AssertionError("mismatch transform must leave held-out inventory")
    for symbol_id, pair in mapping.items():
        original_a, original_b = base._factor_pair(symbol_id)
        if pair[0] == original_a or pair[1] == original_b:
            raise AssertionError("mismatch transform must change both address factors")
    return mapping


def _encode_side(model, symbol_ids, side: str, *, mismatch_seed=None):
    if side not in {"query", "record"}:
        raise ValueError("side must be query or record")
    role = base.QUERY_ROLE_ID if side == "query" else base.RECORD_ROLE_ID
    a_base = base.QUERY_A_BASE if side == "query" else base.RECORD_A_BASE
    b_base = base.QUERY_B_BASE if side == "query" else base.RECORD_B_BASE
    mismatch_map = _build_mismatch_address_map(mismatch_seed) if mismatch_seed is not None else None
    prompts = []
    for raw_id in symbol_ids:
        symbol_id = int(raw_id)
        a_value, b_value = base._factor_pair(symbol_id)
        if mismatch_map is not None:
            if symbol_id not in mismatch_map:
                raise ValueError(f"no mismatch mapping for held-out symbol {symbol_id}")
            a_value, b_value = mismatch_map[symbol_id]
        prompts.append([
            base.BOS_ID, role, a_base + a_value, b_base + b_value, base.SEP_ID
        ])
    prompt_tensor = torch.tensor(prompts, dtype=torch.long)
    hidden = model.forward_layer_range(
        model.token_embedding(prompt_tensor), layer_start=0, layer_end=1
    )["hidden_states"][:, 4]
    return hidden


def _injective_codebook(program, rng):
    """Randomly code each LHS with a unique RHS; query gets random code rank."""
    records = [tuple(map(int, row)) for row in program["records"]]
    lhs_ids = [row[0] for row in records]
    if len(set(lhs_ids)) != len(lhs_ids):
        raise AssertionError("program LHS inventory must be unique")
    if int(program["query_variable"]) not in set(lhs_ids):
        raise AssertionError("gold query LHS missing from candidate records")
    if len(records) > len(CODE_POOL):
        raise ValueError("RHS code pool is smaller than the per-program LHS inventory")
    codes = rng.sample(CODE_POOL, len(records))
    rng.shuffle(codes)
    assigned = dict(zip(lhs_ids, codes))
    target = assigned[int(program["query_variable"])]
    result = dict(program)
    result["records"] = [(lhs, operator, assigned[lhs]) for lhs, operator, _ in records]
    result["target"] = target
    if len({row[2] for row in result["records"]}) != len(records):
        raise AssertionError("RHS codebook must be injective within each program")
    if assigned[int(program["query_variable"])] != int(result["target"]):
        raise AssertionError("gold query-to-target code assignment changed")
    return result


@torch.no_grad()
def _evaluate(model, reader, programs, *, mismatch_side=None, mismatch_seed=None):
    rows = []
    for index, program in enumerate(programs):
        query_id = int(program["query_variable"])
        lhs_ids = [int(row[0]) for row in program["records"]]
        rhs_ids = [int(row[2]) for row in program["records"]]
        query = _encode_side(
            model, [query_id], "query",
            mismatch_seed=mismatch_seed if mismatch_side == "query" else None,
        )
        keys = _encode_side(
            model, lhs_ids, "record",
            mismatch_seed=mismatch_seed if mismatch_side == "record" else None,
        ).unsqueeze(0)
        rhs = torch.tensor([rhs_ids], dtype=torch.long)
        logits, weights = reader(
            query, keys, rhs,
            torch.ones((1, len(lhs_ids)), dtype=torch.bool),
        )
        values = torch.topk(logits[0], k=2).values
        top_index = int(weights.argmax(dim=-1).item())
        prediction = int(logits.argmax(dim=-1).item())
        rhs_mode = _mode(rhs_ids)
        rows.append({
            "index": index,
            "query": query_id,
            "target": int(program["target"]),
            "prediction": prediction,
            "correct": prediction == int(program["target"]),
            "top1_lhs": lhs_ids[top_index],
            "top1_rhs": rhs_ids[top_index],
            "top1_lhs_is_gold": lhs_ids[top_index] == query_id,
            "rhs_mode": rhs_mode,
            "rhs_mode_correct": rhs_mode == int(program["target"]),
            "attention_margin": float((values[0] - values[1]).item()),
        })
    return rows


def _accuracy(rows, key):
    return sum(bool(row[key]) for row in rows) / max(len(rows), 1)


def run(*, steps=600, programs_per_seed=PROGRAMS_PER_SEED, seeds=None):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be positive")
    if isinstance(programs_per_seed, bool) or not isinstance(programs_per_seed, int) or programs_per_seed < 32:
        raise ValueError("programs_per_seed must be an integer >= 32")
    seeds = tuple(base.SEEDS if seeds is None else seeds)
    if not seeds:
        raise ValueError("at least one seed is required")
    torch.set_num_threads(1)
    per_seed = []
    for seed in seeds:
        schedule, schedule_sha = base.build_schedule(seed, steps)
        mode_rows = []
        for mode in MODES:
            (model, reader), training = base.train_one(seed, schedule, mode)
            model.eval()
            reader.eval()
            training = {**training, "schedule_sha256": schedule_sha}
            program_rng = random.Random(seed * 1009 + DEPTH * 97)
            code_rng = random.Random(seed * 1_000_003 + 91_117)
            raw_programs = [
                base.make_program(program_rng, DEPTH, base.HELDOUT_IDS)
                for _ in range(programs_per_seed)
            ]
            programs = [_injective_codebook(p, code_rng) for p in raw_programs]
            paired = base.paired_order_programs(programs, seed * 31 + DEPTH)
            condition_rows = []
            for condition, mismatch_side in (
                ("clean", None),
                ("query_side_only", "query"),
                ("record_side_only", "record"),
            ):
                rows = _evaluate(
                    model, reader, paired,
                    mismatch_side=mismatch_side,
                    mismatch_seed=seed + DEPTH if mismatch_side else None,
                )
                condition_rows.append({
                    "condition": condition,
                    "paired_accuracy": _accuracy(rows, "correct"),
                    "paired_top1_lhs_accuracy": _accuracy(rows, "top1_lhs_is_gold"),
                    "paired_rhs_mode_baseline_accuracy": _accuracy(rows, "rhs_mode_correct"),
                    "paired_count": len(rows),
                    "rows": rows,
                })
            target_counts = collections.Counter(int(p["target"]) for p in programs)
            query_targets = collections.defaultdict(collections.Counter)
            for p in programs:
                query_targets[int(p["query_variable"])][int(p["target"])] += 1
            query_mode_hits = sum(max(counts.values()) for counts in query_targets.values())
            rhs_mode_hits = sum(
                _mode([int(row[2]) for row in p["records"]]) == int(p["target"])
                for p in programs
            )
            baselines = {
                "global_target_mode_accuracy": max(target_counts.values()) / programs_per_seed,
                "query_conditioned_target_mode_accuracy": query_mode_hits / programs_per_seed,
                "per_program_rhs_mode_accuracy": rhs_mode_hits / programs_per_seed,
                "target_code_counts": dict(target_counts),
                "all_program_rhs_values_injective": all(
                    len({int(row[2]) for row in p["records"]}) == len(p["records"])
                    for p in programs
                ),
            }
            gates = {
                "clean_accuracy": condition_rows[0]["paired_accuracy"] >= POSITIVE_MIN,
                "clean_top1_lhs": condition_rows[0]["paired_top1_lhs_accuracy"] >= POSITIVE_MIN,
                "query_side_negative": condition_rows[1]["paired_accuracy"] <= NEGATIVE_MAX,
                "record_side_negative": condition_rows[2]["paired_accuracy"] <= NEGATIVE_MAX,
                "global_baseline": baselines["global_target_mode_accuracy"] <= BASELINE_MAX,
                "query_conditioned_baseline": baselines["query_conditioned_target_mode_accuracy"] <= BASELINE_MAX,
                "per_program_rhs_mode_baseline": baselines["per_program_rhs_mode_accuracy"] <= BASELINE_MAX,
                "injective_codebook": baselines["all_program_rhs_values_injective"],
            }
            mode_rows.append({
                "mode": mode,
                "training": training,
                "baselines": baselines,
                "conditions": condition_rows,
                "acceptance_gates": gates,
                "failed_gates": [name for name, passed in gates.items() if not passed],
            })
        per_seed.append({"seed": seed, "modes": mode_rows})
    failed = [
        f"seed_{seed_row['seed']}/{mode_row['mode']}/{gate}"
        for seed_row in per_seed for mode_row in seed_row["modes"]
        for gate, passed in mode_row["acceptance_gates"].items() if not passed
    ]
    return {
        "schema_version": 1,
        "experiment": "native_kv_balanced_injective_rhs_negative_control_v3",
        "scope": (
            "depth-1 held-out synthetic KV address task; per-program RHS values "
            "are random and injective; not natural-language understanding or production evidence"
        ),
        "protocol": {
            "seeds": list(seeds),
            "depths": [DEPTH],
            "programs_per_seed": programs_per_seed,
            "paired_rows_per_seed": programs_per_seed * 2,
            "training_steps": steps,
            "modes": list(MODES),
            "rhs_code_pool": [min(CODE_POOL), max(CODE_POOL)],
            "rhs_values_injective_per_program": True,
            "mismatch_transform": "full-address injective map from held-out pairs to distinct non-held-out pairs; both A and B change",
            "mismatch_transform_injective": True,
            "mismatch_changes_both_address_factors": True,
            "mismatch_outputs_outside_heldout_inventory": True,
            "target_code_rank_randomized": True,
            "positive_accuracy_minimum": POSITIVE_MIN,
            "positive_top1_lhs_minimum": POSITIVE_MIN,
            "negative_control_maximum": NEGATIVE_MAX,
            "query_free_baseline_maximum": BASELINE_MAX,
            "thresholds_frozen_before_run": True,
        },
        "seeds": per_seed,
        "failed_acceptance_gates": failed,
        "all_gates_pass": not failed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--programs-per-seed", type=int, default=PROGRAMS_PER_SEED)
    parser.add_argument("--output", default="artifacts/native_kv_balanced_injective_negative_control_v3.json")
    args = parser.parse_args()
    result = run(steps=args.steps, programs_per_seed=args.programs_per_seed)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "experiment": result["experiment"],
        "protocol": result["protocol"],
        "all_gates_pass": result["all_gates_pass"],
        "failed_acceptance_gates": result["failed_acceptance_gates"],
    }, indent=2))
    raise SystemExit(0 if result["all_gates_pass"] else 1)


if __name__ == "__main__":
    main()
