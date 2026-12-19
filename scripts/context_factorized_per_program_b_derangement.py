"""Factor-address causal controls for factorized disjoint-namespace KV retrieval.

The positive task and training schedule are inherited unchanged from the
factorized native KV experiment.  The primary new negative control applies an
independent, seeded, no-fixed-point B permutation inside each A group for each
logical program and corruption draw.  A-only/B-only factor collapses are diagnostic arms;
they are not mixed into the positive-accuracy denominator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
from pathlib import Path

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base

POSITIVE_MODES = ("fixed_identity", "shared_learnable")
CORRUPTION_DRAWS = 4
FAMILYWISE_ALPHA = 0.01
B_DERANGEMENT_COMPARISONS = len(base.SEEDS) * len(base.EVAL_DEPTHS)
B_DERANGEMENT_COMPARISONS *= len(POSITIVE_MODES) * 2  # two splits: seen and unseen
PER_COMPARISON_ALPHA = FAMILYWISE_ALPHA / B_DERANGEMENT_COMPARISONS


def _random_no_fixed_point_permutation(size: int, rng: random.Random) -> tuple[int, ...]:
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("derangement size must be an integer >= 2")
    values = tuple(range(size))
    for _ in range(10_000):
        candidate = list(values)
        rng.shuffle(candidate)
        if all(source != target for source, target in enumerate(candidate)):
            return tuple(candidate)
    raise RuntimeError("could not sample a no-fixed-point permutation")


def make_per_a_b_derangement(seed: int) -> dict[int, dict[int, int]]:
    """Independently derange B values within every A group."""
    rng = random.Random(seed)
    result = {}
    for a_value in range(base.FACTOR_A_VALUES):
        permutation = _random_no_fixed_point_permutation(
            base.FACTOR_B_VALUES, rng
        )
        result[a_value] = {
            b_value: permutation[b_value]
            for b_value in range(base.FACTOR_B_VALUES)
        }
    for a_value, mapping in result.items():
        expected = set(range(base.FACTOR_B_VALUES))
        if set(mapping) != expected or set(mapping.values()) != expected:
            raise AssertionError(f"B mapping for A={a_value} is not bijective")
        if any(source == target for source, target in mapping.items()):
            raise AssertionError(f"B mapping for A={a_value} has a fixed point")
    return result


def _prompt_ids(symbol_ids, side: str, *, condition: str = "full",
                b_derangement=None):
    if side not in {"query", "record"}:
        raise ValueError("side must be query or record")
    if condition not in {"full", "a_only", "b_only", "b_deranged"}:
        raise ValueError("unknown factor condition")
    role = base.QUERY_ROLE_ID if side == "query" else base.RECORD_ROLE_ID
    a_base = base.QUERY_A_BASE if side == "query" else base.RECORD_A_BASE
    b_base = base.QUERY_B_BASE if side == "query" else base.RECORD_B_BASE
    rows = []
    for raw_id in symbol_ids:
        a_value, b_value = base._factor_pair(int(raw_id))
        # Collapse the hidden factor to its already-trained value-0 token.
        # This avoids introducing out-of-distribution learned mask embeddings.
        if condition == "a_only":
            b_value = 0
        elif condition == "b_only":
            a_value = 0
        if side == "record" and condition == "b_deranged":
            if b_derangement is None:
                raise ValueError("B derangement map is required for b_deranged")
            b_value = b_derangement[a_value][b_value]
        rows.append([
            base.BOS_ID, role, a_base + a_value, b_base + b_value, base.SEP_ID
        ])
    return torch.tensor(rows, dtype=torch.long)


def _encode_side(model, symbol_ids, side: str, *, condition: str = "full",
                 b_derangement=None):
    prompts = _prompt_ids(
        symbol_ids, side, condition=condition, b_derangement=b_derangement
    )
    return model.forward_layer_range(
        model.token_embedding(prompts), layer_start=0, layer_end=1
    )["hidden_states"][:, 4]


@torch.no_grad()
def _predict(model, reader, program, *, condition: str = "full",
             b_derangement=None):
    current = int(program["query_variable"])
    trace = []
    for _ in range(8):
        lhs_ids = [row[0] for row in program["records"]]
        rhs_ids = torch.tensor([[row[2] for row in program["records"]]], dtype=torch.long)
        query = _encode_side(
            model, [current], "query",
            condition="full" if condition == "b_deranged" else condition,
        )
        keys = _encode_side(
            model, lhs_ids, "record", condition=condition,
            b_derangement=b_derangement,
        ).unsqueeze(0)
        mask = torch.ones((1, len(lhs_ids)), dtype=torch.bool)
        logits, weights = reader(query, keys, rhs_ids, mask)
        top_index = int(weights.argmax(dim=-1).item())
        next_value = int(logits.argmax(dim=-1).item())
        trace.append({
            "query_variable": current,
            "top1_lhs_variable": lhs_ids[top_index],
            "predicted_next": next_value,
        })
        current = next_value
        if current in base.CONSTANT_IDS or current not in base.SYMBOL_TO_PAIR:
            break
    return current, trace


@torch.no_grad()
def _evaluate(model, reader, programs, *, condition: str = "full",
              b_derangements=None):
    rows = []
    for index, program in enumerate(programs):
        mapping = None if b_derangements is None else b_derangements[index]
        prediction, trace = _predict(
            model, reader, program, condition=condition,
            b_derangement=mapping,
        )
        rows.append({
            "prediction": prediction,
            "gold": int(program["target"]),
            "correct": prediction == int(program["target"]),
            "hops_reached": len(trace),
            "trace": trace,
        })
    return rows


def _exact_binomial_upper_tail(successes: int, trials: int) -> float:
    if trials <= 0:
        return 1.0
    return sum(math.comb(trials, k) for k in range(successes, trials + 1)) / (2 ** trials)


def _paired_sign_test(correct_predictions, corrupted_predictions, gold):
    if not (len(correct_predictions) == len(corrupted_predictions) == len(gold)):
        raise ValueError("paired arrays must have equal lengths")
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
        "correct_only_correct_programs": wins,
        "corrupted_only_correct_programs": losses,
        "discordant_logical_programs": discordant,
        "one_sided_exact_sign_test_p": p_value,
        "familywise_adjusted_alpha": PER_COMPARISON_ALPHA,
        "correct_memory_significantly_better": (
            wins > losses and p_value <= PER_COMPARISON_ALPHA
        ),
    }


def _factor_ambiguity(program, factor: str):
    if factor not in {"a", "b"}:
        raise ValueError("factor must be a or b")
    records = [row[0] for row in program["records"]]
    counts = []
    for query_id in program["path"]:
        query_a, query_b = base._factor_pair(query_id)
        target = query_a if factor == "a" else query_b
        counts.append(sum(
            (base._factor_pair(lhs)[0] if factor == "a" else base._factor_pair(lhs)[1])
            == target
            for lhs in records
        ))
    return counts


def _per_hop_diagnostics(programs, rows, depth: int):
    diagnostics = []
    for hop in range(depth):
        reached = [
            index for index, row in enumerate(rows)
            if len(row["trace"]) > hop
        ]
        query_ok, lhs_ok, next_ok = [], [], []
        for index in reached:
            program = programs[index]
            expected_query = int(program["path"][hop])
            expected_next = (
                int(program["path"][hop + 1])
                if hop + 1 < len(program["path"])
                else int(program["target"])
            )
            trace = rows[index]["trace"][hop]
            query_ok.append(trace["query_variable"] == expected_query)
            lhs_ok.append(trace["top1_lhs_variable"] == expected_query)
            next_ok.append(trace["predicted_next"] == expected_next)
        diagnostics.append({
            "hop": hop + 1,
            "hops_reached": len(reached),
            "total_examples": len(programs),
            "hop_execution_rate": len(reached) / max(len(programs), 1),
            "query_identity_accuracy": statistics.mean(query_ok) if query_ok else None,
            "record_lhs_accuracy": statistics.mean(lhs_ok) if lhs_ok else None,
            "next_token_accuracy": statistics.mean(next_ok) if next_ok else None,
        })
    return diagnostics


def _depth_diagnostic(model, reader, programs, factor: str):
    rows = _evaluate(model, reader, programs, condition=f"{factor}_only")
    ambiguity = [_factor_ambiguity(program, factor) for program in programs]
    ambiguous = [
        index for index, counts in enumerate(ambiguity)
        if counts and all(count > 1 for count in counts)
    ]
    return {
        "condition": f"{factor}_only",
        "logical_program_count": len(programs),
        "accuracy": statistics.mean(row["correct"] for row in rows),
        "path_factor_candidate_counts": ambiguity,
        "all_path_queries_ambiguous_program_count": len(ambiguous),
        "all_path_queries_ambiguous_accuracy": (
            statistics.mean(rows[index]["correct"] for index in ambiguous)
            if ambiguous else None
        ),
        "ambiguous_program_indices": ambiguous,
    }


def _evaluate_b_derangement_draw(model, reader, expanded, logical_programs,
                                 seed: int, depth: int, draw: int):
    maps = []
    corruption_seeds = []
    for program_index in range(len(logical_programs)):
        corruption_seed = (
            seed * 1_000_003 + depth * 10_007
            + program_index * 101 + draw * 1_000_033
        )
        corruption_seeds.append(corruption_seed)
        maps.append(make_per_a_b_derangement(corruption_seed))
    # paired_order_programs emits adjacent original/reversed variants; the
    # same logical program's exact A->B maps are reused for both.
    expanded_maps = [maps[index // 2] for index in range(len(expanded))]
    rows = _evaluate(
        model, reader, expanded, condition="b_deranged",
        b_derangements=expanded_maps,
    )
    order_invariant = all(
        rows[index]["prediction"] == rows[index + 1]["prediction"]
        for index in range(0, len(rows), 2)
    )
    logical_rows = rows[::2]
    fingerprints = [
        hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
        for mapping in maps
    ]
    return logical_rows, order_invariant, fingerprints, corruption_seeds


def run(*, steps: int = 600, draws: int = CORRUPTION_DRAWS):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("draws must be an integer >= 2")
    torch.set_num_threads(1)
    per_seed = []
    for seed in base.SEEDS:
        schedule, schedule_sha = base.build_schedule(seed, steps)
        mode_rows = []
        for mode in POSITIVE_MODES:
            (model, reader), training = base.train_one(seed, schedule, mode)
            training["schedule_sha256"] = schedule_sha
            split_rows = []
            for split, ids in (("seen", base.EVAL_SEEN_IDS), ("unseen", base.HELDOUT_IDS)):
                depth_rows = []
                for depth in base.EVAL_DEPTHS:
                    eval_seed = seed * 1009 + depth + (0 if split == "seen" else 90_001)
                    rng = random.Random(eval_seed)
                    programs = [
                        base.make_program(rng, depth, ids)
                        for _ in range(base.EVAL_PROGRAMS_PER_DEPTH)
                    ]
                    expanded = base.paired_order_programs(programs, seed * 13 + depth)
                    correct_rows = _evaluate(model, reader, expanded)
                    correct_logical = correct_rows[::2]
                    gold = [int(program["target"]) for program in programs]
                    b_draw_rows = []
                    b_draw_accuracies = []
                    b_draw_order_invariance = []
                    fingerprints = []
                    corruption_seeds = []
                    for draw in range(draws):
                        logical_rows, order_ok, draw_fingerprints, draw_seeds = _evaluate_b_derangement_draw(
                            model, reader, expanded, programs, seed, depth, draw
                        )
                        b_draw_rows.append(logical_rows)
                        b_draw_accuracies.append(statistics.mean(row["correct"] for row in logical_rows))
                        b_draw_order_invariance.append(order_ok)
                        fingerprints.append(draw_fingerprints)
                        corruption_seeds.append(draw_seeds)
                    per_program_majority = []
                    for program_index in range(len(programs)):
                        hits = sum(
                            b_draw_rows[draw][program_index]["correct"]
                            for draw in range(draws)
                        )
                        per_program_majority.append(hits > draws / 2)
                    b_majority_predictions = [
                        gold[index] if per_program_majority[index] else -1
                        for index in range(len(programs))
                    ]
                    b_majority_accuracy = statistics.mean(per_program_majority)
                    b_test = _paired_sign_test(
                        [row["prediction"] for row in correct_logical],
                        b_majority_predictions,
                        gold,
                    )
                    depth_rows.append({
                        "depth": depth,
                        "evaluation_seed": eval_seed,
                        "logical_program_count": len(programs),
                        "correct_memory_accuracy": statistics.mean(row["correct"] for row in correct_logical),
                        "correct_memory_order_invariance": all(
                            correct_rows[index]["prediction"] == correct_rows[index + 1]["prediction"]
                            for index in range(0, len(correct_rows), 2)
                        ),
                        "per_hop": _per_hop_diagnostics(programs, correct_logical, depth),
                        "per_program_per_a_b_derangement": {
                            "draw_count": draws,
                            "per_draw_accuracy": b_draw_accuracies,
                            "program_majority_accuracy": b_majority_accuracy,
                            "paired_test": b_test,
                            "all_draws_order_invariant": all(b_draw_order_invariance),
                            "draw_order_invariance": b_draw_order_invariance,
                            "per_program_per_draw_corruption_seeds": corruption_seeds,
                            "per_program_per_draw_map_fingerprints": fingerprints,
                        },
                        "a_only_diagnostic": _depth_diagnostic(model, reader, programs, "a"),
                        "b_only_diagnostic": _depth_diagnostic(model, reader, programs, "b"),
                    })
                split_rows.append({"split": split, "depths": depth_rows})
            mode_rows.append({"training": training, "splits": split_rows})
        per_seed.append({"seed": seed, "modes": mode_rows})

    gates = {
        "all_factor_values_seen_in_training": (
            all(any(a == value for a, _ in base.TRAIN_PAIRS) for value in range(base.FACTOR_A_VALUES))
            and all(any(b == value for _, b in base.TRAIN_PAIRS) for value in range(base.FACTOR_B_VALUES))
        ),
        "query_record_attribute_token_namespaces_disjoint": (
            set(range(base.QUERY_A_BASE, base.QUERY_A_BASE + base.FACTOR_A_VALUES))
            | set(range(base.QUERY_B_BASE, base.QUERY_B_BASE + base.FACTOR_B_VALUES))
        ).isdisjoint(
            set(range(base.RECORD_A_BASE, base.RECORD_A_BASE + base.FACTOR_A_VALUES))
            | set(range(base.RECORD_B_BASE, base.RECORD_B_BASE + base.FACTOR_B_VALUES))
        ),
        "semantic_symbol_ids_absent_from_address_prompts": set(base.TRAIN_IDS + base.HELDOUT_IDS).isdisjoint(
            set(base._prompt_ids(base.TRAIN_IDS + base.HELDOUT_IDS, "query").reshape(-1).tolist())
            | set(base._prompt_ids(base.TRAIN_IDS + base.HELDOUT_IDS, "record").reshape(-1).tolist())
        ),
    }
    for mode_index, mode in enumerate(POSITIVE_MODES):
        gates[f"{mode}_training_probe_accuracy_all_seeds"] = all(
            seed_row["modes"][mode_index]["training"]["training_probe_accuracy"] >= base.MIN_ACCURACY
            for seed_row in per_seed
        )
        for split_index, split in enumerate(("seen", "unseen")):
            depth_cells = [
                (seed_row["seed"], row)
                for seed_row in per_seed
                for row in seed_row["modes"][mode_index]["splits"][split_index]["depths"]
            ]
            gates[f"{mode}_{split}_correct_memory_accuracy_all_seed_depths"] = all(
                row["correct_memory_accuracy"] >= base.MIN_ACCURACY
                for _, row in depth_cells
            )
            gates[f"{mode}_{split}_correct_memory_order_invariance"] = all(
                row["correct_memory_order_invariance"] for _, row in depth_cells
            )
            gates[f"{mode}_{split}_execution_coverage_all_seed_depths"] = all(
                hop["hop_execution_rate"] >= base.MIN_ACCURACY
                for _, row in depth_cells for hop in row["per_hop"]
            )
            gates[f"{mode}_{split}_per_hop_accuracy_all_seed_depths"] = all(
                hop["hops_reached"] > 0
                and hop["query_identity_accuracy"] is not None
                and hop["query_identity_accuracy"] >= base.MIN_ACCURACY
                and hop["record_lhs_accuracy"] >= base.MIN_ACCURACY
                and hop["next_token_accuracy"] >= base.MIN_ACCURACY
                for _, row in depth_cells for hop in row["per_hop"]
            )
            gates[f"{mode}_{split}_per_program_per_a_b_derangement_negative_control"] = all(
                row["per_program_per_a_b_derangement"]["program_majority_accuracy"] <= 0.50
                and row["per_program_per_a_b_derangement"]["paired_test"]["correct_memory_significantly_better"]
                and row["per_program_per_a_b_derangement"]["all_draws_order_invariant"]
                for _, row in depth_cells
            )
    failed = [name for name, passed in gates.items() if not passed]
    return {
        "schema_version": 1,
        "experiment": "factorized_per_program_per_a_b_derangement_and_single_factor_diagnostics",
        "scope": "synthetic factor-address mechanism evidence only; not natural-language generalization",
        "protocol": {
            "steps_per_seed": steps,
            "seeds": list(base.SEEDS),
            "positive_modes": list(POSITIVE_MODES),
            "evaluation_depths": list(base.EVAL_DEPTHS),
            "programs_per_seed_depth": base.EVAL_PROGRAMS_PER_DEPTH,
            "independent_b_factor_corruption_draws_per_program": draws,
            "b_factor_derangement": (
                "For every logical program and draw, independently sample one no-fixed-point "
                "bijection over B={0..7} inside each A={0..5} group. Apply only to record-side "
                "B factor tokens; preserve query, record A, operators, RHS values and gold."
            ),
            "a_only": "Collapse B to its in-vocabulary value-0 token on both query and record prompts; A remains visible.",
            "b_only": "Collapse A to its in-vocabulary value-0 token on both query and record prompts; B remains visible.",
            "single_factor_controls_are_diagnostics_not_positive_accuracy_denominators": True,
            "single_factor_controls_are_inference_time_factor_collapses_of_the_two_factor_trained_candidate": True,
            "logical_programs_are_statistical_units": True,
            "record_order_pairs_are_not_independent": True,
            "b_derangement_familywise_alpha": FAMILYWISE_ALPHA,
            "b_derangement_comparisons": B_DERANGEMENT_COMPARISONS,
            "b_derangement_per_comparison_alpha": PER_COMPARISON_ALPHA,
            "positive_accuracy_threshold": base.MIN_ACCURACY,
            "factor_split": {
                "factor_a_values": base.FACTOR_A_VALUES,
                "factor_b_values": base.FACTOR_B_VALUES,
                "train_pairs": [list(x) for x in base.TRAIN_PAIRS],
                "heldout_pairs": [list(x) for x in base.HELDOUT_PAIRS],
            },
        },
        "per_seed": per_seed,
        "acceptance_gates": gates,
        "failed_acceptance_gates": failed,
        "provenance": {
            "experiment_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "base_experiment_source_sha256": hashlib.sha256(
                Path(base.__file__).read_bytes()
            ).hexdigest(),
            "torch_version": str(torch.__version__),
            "python_version": platform.python_version(),
        },
    }


def main(output_path: str, steps: int, draws: int):
    result = run(steps=steps, draws=draws)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--draws", type=int, default=CORRUPTION_DRAWS)
    parser.add_argument(
        "--output",
        default="artifacts/context_factorized_per_program_b_derangement.json",
    )
    args = parser.parse_args()
    result = main(args.output, args.steps, args.draws)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)
