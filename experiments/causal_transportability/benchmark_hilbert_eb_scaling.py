"""Deterministic size/runtime smoke for the isolated CT-EXP-018 candidate.

This is an engineering benchmark, not a coverage experiment. It does not
change the production McDiarmid path or launch any formal simulation.
"""
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import (
    hilbert_empirical_bernstein_mmd,
    rbf_gram,
)


def run_benchmark(caps: list[int], *, seed: int, dimension: int, bandwidth: float) -> dict:
    rng = np.random.default_rng(seed)
    results = []
    for n in caps:
        # Independent iid draws; order is fixed by the RNG, never sorted by values.
        source_x = rng.normal(size=(n, dimension))
        target_x = rng.normal(loc=0.15, size=(n, dimension))
        rss_before_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        started = time.perf_counter()
        source_gram = rbf_gram(source_x, bandwidth=bandwidth)
        target_gram = rbf_gram(target_x, bandwidth=bandwidth)
        cross_gram = rbf_gram(source_x, target_x, bandwidth=bandwidth)
        result = hilbert_empirical_bernstein_mmd(
            source_gram, target_gram, cross_gram, 0.025
        )
        elapsed = time.perf_counter() - started
        rss_after_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gram_bytes = int(source_gram.nbytes + target_gram.nbytes + cross_gram.nbytes)
        if not np.isfinite(result["mmd_upper"]):
            raise ArithmeticError(f"non-finite MMD upper bound at cap={n}")
        if not np.isclose(result["source"]["weights"].sum(), 1.0, atol=1e-10):
            raise ArithmeticError(f"source weights do not sum to one at cap={n}")
        if not np.isclose(result["target"]["weights"].sum(), 1.0, atol=1e-10):
            raise ArithmeticError(f"target weights do not sum to one at cap={n}")
        results.append({
            "cap_per_domain": n,
            "elapsed_seconds": round(elapsed, 6),
            "gram_bytes_total": gram_bytes,
            "rss_high_water_before_kib": int(rss_before_kib),
            "rss_high_water_after_kib": int(rss_after_kib),
            "weighted_empirical_mmd": result["weighted_empirical_mmd"],
            "mmd_upper": result["mmd_upper"],
            "source_radius": result["source_radius"],
            "target_radius": result["target_radius"],
            "finite": True,
            "weights_normalized": True,
        })
    return {
        "experiment": "CT-EXP-018 engineering size/runtime smoke",
        "seed": seed,
        "dimension": dimension,
        "bandwidth": bandwidth,
        "alpha_mmd": 0.025,
        "caps": results,
        "interpretation": (
            "Runtime and numerical smoke only; not a coverage study, not a formal "
            "simulation, and not production adoption evidence."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caps", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--dimension", type=int, default=8)
    parser.add_argument("--bandwidth", type=float, default=1.5)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if any(n < 2 for n in args.caps) or args.dimension < 1:
        parser.error("caps must be >= 2 and dimension must be >= 1")
    report = run_benchmark(
        args.caps, seed=args.seed, dimension=args.dimension, bandwidth=args.bandwidth
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        from pathlib import Path
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
