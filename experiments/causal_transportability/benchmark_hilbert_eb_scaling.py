"""Deterministic size/runtime smoke for Gram and streaming CT-EXP-018 candidates.

Engineering benchmark only. It does not change the production McDiarmid path
or launch any formal simulation.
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
from experiments.causal_transportability.hilbert_eb_streaming_prototype import (
    hilbert_empirical_bernstein_mmd_streaming,
)


def run_benchmark(
    caps: list[int], *, seed: int, dimension: int, bandwidth: float, block_size: int
) -> dict:
    rng = np.random.default_rng(seed)
    results = []
    for n in caps:
        # Independent iid draws; order is fixed by the RNG, never sorted by values.
        source_x = rng.normal(size=(n, dimension))
        target_x = rng.normal(loc=0.15, size=(n, dimension))

        stream_rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stream_started = time.perf_counter()
        streamed = hilbert_empirical_bernstein_mmd_streaming(
            source_x, target_x, 0.025, bandwidth=bandwidth, block_size=block_size
        )
        stream_elapsed = time.perf_counter() - stream_started
        stream_rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stream_center = float(streamed["weighted_empirical_mmd"])
        stream_upper = float(streamed["mmd_upper"])
        del streamed

        gram_rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gram_started = time.perf_counter()
        source_gram = rbf_gram(source_x, bandwidth=bandwidth)
        target_gram = rbf_gram(target_x, bandwidth=bandwidth)
        cross_gram = rbf_gram(source_x, target_x, bandwidth=bandwidth)
        result = hilbert_empirical_bernstein_mmd(
            source_gram, target_gram, cross_gram, 0.025
        )
        gram_elapsed = time.perf_counter() - gram_started
        gram_rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gram_bytes = int(source_gram.nbytes + target_gram.nbytes + cross_gram.nbytes)

        if not np.isfinite(result["mmd_upper"]):
            raise ArithmeticError(f"non-finite MMD upper bound at cap={n}")
        if not np.isclose(result["source"]["weights"].sum(), 1.0, atol=1e-10):
            raise ArithmeticError(f"source weights do not sum to one at cap={n}")
        if not np.isclose(result["target"]["weights"].sum(), 1.0, atol=1e-10):
            raise ArithmeticError(f"target weights do not sum to one at cap={n}")
        center_difference = abs(stream_center - result["weighted_empirical_mmd"])
        upper_difference = abs(stream_upper - result["mmd_upper"])
        if center_difference > 1e-8 or upper_difference > 1e-8:
            raise ArithmeticError(
                f"streaming/Gram mismatch at cap={n}: center={center_difference}, upper={upper_difference}"
            )

        feature_bytes = int(source_x.nbytes + target_x.nbytes)
        max_cross_block_bytes = int(n * min(n, block_size) * np.dtype(float).itemsize)
        estimated_stream_working_bytes = feature_bytes + max_cross_block_bytes
        results.append({
            "cap_per_domain": n,
            "elapsed_seconds": round(gram_elapsed, 6),
            "gram_bytes_total": gram_bytes,
            "rss_high_water_before_kib": int(gram_rss_before),
            "rss_high_water_after_kib": int(gram_rss_after),
            "weighted_empirical_mmd": result["weighted_empirical_mmd"],
            "mmd_upper": result["mmd_upper"],
            "source_radius": result["source_radius"],
            "target_radius": result["target_radius"],
            "finite": True,
            "weights_normalized": True,
            "streaming_elapsed_seconds": round(stream_elapsed, 6),
            "streaming_rss_high_water_before_kib": int(stream_rss_before),
            "streaming_rss_high_water_after_kib": int(stream_rss_after),
            "streaming_block_size": block_size,
            "streaming_feature_bytes": feature_bytes,
            "streaming_max_cross_block_bytes": max_cross_block_bytes,
            "streaming_estimated_feature_plus_block_bytes": estimated_stream_working_bytes,
            "streaming_to_gram_estimated_memory_ratio": estimated_stream_working_bytes / gram_bytes,
            "streaming_center_abs_difference": center_difference,
            "streaming_upper_abs_difference": upper_difference,
        })
        del source_gram, target_gram, cross_gram, result

    return {
        "experiment": "CT-EXP-018 Gram-vs-streaming engineering size/runtime smoke",
        "seed": seed,
        "dimension": dimension,
        "bandwidth": bandwidth,
        "alpha_mmd": 0.025,
        "streaming_block_size": block_size,
        "caps": results,
        "interpretation": (
            "Runtime, memory, and numerical equivalence smoke only; not a coverage study, "
            "not a formal simulation, and not production adoption evidence."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caps", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--dimension", type=int, default=8)
    parser.add_argument("--bandwidth", type=float, default=1.5)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if any(n < 2 for n in args.caps) or args.dimension < 1 or args.block_size < 1:
        parser.error("caps must be >= 2, dimension >= 1, and block-size >= 1")
    report = run_benchmark(
        args.caps, seed=args.seed, dimension=args.dimension,
        bandwidth=args.bandwidth, block_size=args.block_size,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\\n"
    if args.output:
        from pathlib import Path
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
