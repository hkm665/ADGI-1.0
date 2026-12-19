"""Independent program-draw audit for PR261 baseline estimators.

No model training occurs. Each replicate uses a fresh deterministic RNG stream
for program generation, independent of the model-training seed. Synthetic
depth-1 KV only; this audits nuisance-baseline stability, not model capability.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import context_factorized_disjoint_namespace_native_kv as base
import context_pr261_balanced_injective_kv_control as experiment

SEEDS = (1729, 2718, 31415, 42424, 65537)
DEPTH = 1
BASELINE_MAX = 0.20
DRAW_SEED_OFFSET = 900_000_001


def audit_one(seed: int, replicate: int, programs_per_draw: int) -> dict:
    # The draw stream is keyed by replicate and model seed but is disjoint from
    # the original training/evaluation program RNG stream.
    draw_seed = DRAW_SEED_OFFSET + replicate * 1_000_003 + seed * 97
    program_rng = random.Random(draw_seed)
    code_rng = random.Random(draw_seed + 700_000_003)
    raw_programs = [
        base.make_program(program_rng, DEPTH, base.HELDOUT_IDS)
        for _ in range(programs_per_draw)
    ]
    # Critical: reproduce PR261's per-program injective RHS codebook.
    # Omitting this transform changes the task distribution and makes the
    # baseline audit incomparable to the accepted matrix.
    programs = [
        experiment._injective_codebook(program, code_rng)
        for program in raw_programs
    ]
    if not all(
        len({int(row[2]) for row in p["records"]}) == len(p["records"])
        for p in programs
    ):
        raise AssertionError("independent draw contains a non-injective RHS codebook")
    target_counts = collections.Counter(int(p["target"]) for p in programs)
    query_targets: dict[int, collections.Counter] = {}
    rhs_mode_hits = 0
    for p in programs:
        q = int(p["query_variable"])
        query_targets.setdefault(q, collections.Counter())[int(p["target"])] += 1
        rhs_mode_hits += (
            experiment._mode([int(row[2]) for row in p["records"]])
            == int(p["target"])
        )
    query_mode_hits = sum(max(counts.values()) for counts in query_targets.values())
    return {
        "seed": seed,
        "replicate": replicate,
        "draw_seed": draw_seed,
        "programs": programs_per_draw,
        "global_target_mode_accuracy": max(target_counts.values()) / programs_per_draw,
        "query_conditioned_target_mode_accuracy": query_mode_hits / programs_per_draw,
        "per_program_rhs_mode_accuracy": rhs_mode_hits / programs_per_draw,
        "query_group_count": len(query_targets),
        "all_program_rhs_values_injective": all(
            len({int(row[2]) for row in p["records"]}) == len(p["records"])
            for p in programs
        ),
    }


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))]


def summarize(rows: list[dict], metric: str) -> dict:
    values = [float(row[metric]) for row in rows]
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95_empirical": quantile(values, 0.95),
        "maximum": max(values),
        "minimum": min(values),
        "draws_over_frozen_0_20_gate": sum(v > BASELINE_MAX for v in values),
        "draw_count": len(values),
    }


def run(replicates: int = 30, programs_per_draw: int = 384) -> dict:
    if replicates < 2 or programs_per_draw < 1:
        raise ValueError("replicates must be >=2 and programs_per_draw >=1")
    rows = [
        audit_one(seed, rep, programs_per_draw)
        for seed in SEEDS
        for rep in range(replicates)
    ]
    metrics = (
        "global_target_mode_accuracy",
        "query_conditioned_target_mode_accuracy",
        "per_program_rhs_mode_accuracy",
    )
    by_seed = {}
    for seed in SEEDS:
        subset = [row for row in rows if row["seed"] == seed]
        by_seed[str(seed)] = {
            metric: summarize(subset, metric) for metric in metrics
        }
    aggregate = {metric: summarize(rows, metric) for metric in metrics}
    query_worst = max(
        rows, key=lambda row: row["query_conditioned_target_mode_accuracy"]
    )
    return {
        "experiment": "pr261_independent_program_draw_baseline_audit_v1",
        "scope": "synthetic depth-1 KV baseline-estimator audit; no model training",
        "protocol": {
            "model_seeds": list(SEEDS),
            "independent_replicates_per_seed": replicates,
            "programs_per_replicate": programs_per_draw,
            "total_program_draws": len(rows),
            "draw_seed_offset": DRAW_SEED_OFFSET,
            "draw_stream": "replicate-keyed independent program RNG plus independent codebook RNG; does not reuse original matrix RNG streams",
            "rhs_transform": "same per-program injective randomized codebook as PR261 factor-channel matrix",
            "codebook_injectivity_asserted": True,
            "frozen_baseline_maximum": BASELINE_MAX,
            "no_threshold_changes": True,
        },
        "aggregate": aggregate,
        "per_seed": by_seed,
        "worst_query_conditioned_draw": query_worst,
        "all_query_conditioned_draws_pass": aggregate[
            "query_conditioned_target_mode_accuracy"
        ]["draws_over_frozen_0_20_gate"] == 0,
        "draws": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--programs-per-draw", type=int, default=384)
    parser.add_argument("--output", default="artifacts/pr261_independent_draw_baseline_audit.json")
    args = parser.parse_args()
    result = run(args.replicates, args.programs_per_draw)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "draws"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
