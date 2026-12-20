"""Runtime benchmark for CT-EXP-017 blockwise exact empirical RBF MMD."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from experiments.causal_transportability.run_mmd_exp010 import empirical_rbf_mmd
from experiments.causal_transportability.run_mmd_exp010_scaling import scaling_caps, mmd_scaling_metrics


def benchmark(repeats: int = 3, seed: int = 20261220, block: int = 128) -> dict:
    if repeats < 1 or block < 1:
        raise ValueError("repeats and block must be positive")
    rng = np.random.default_rng(seed)
    xs_full = rng.multivariate_normal(np.zeros(4), np.eye(4), size=2400)
    xt_full = rng.multivariate_normal(np.ones(4) * 0.2, np.eye(4) * 1.2, size=2400)
    rows = []
    for scenario, ns, nt in (("equal_2400", 2400, 2400), ("severe_small_source", 700, 2400)):
        si = rng.permutation(ns)
        ti = rng.permutation(nt)
        for ms, mt in scaling_caps(ns, nt):
            xs = xs_full[si[:ms]]
            xt = xt_full[ti[:mt]]
            # Warm-up avoids measuring one-time import/dispatch overhead.
            value = empirical_rbf_mmd(xs[:min(ms, 64)], xt[:min(mt, 64)], 1.0, block=block)
            timings = []
            for _ in range(repeats):
                start = time.perf_counter()
                value = empirical_rbf_mmd(xs, xt, 1.0, block=block)
                timings.append(time.perf_counter() - start)
            metrics = mmd_scaling_metrics(ms, mt)
            rows.append({
                "scenario": scenario,
                "n_source": ms,
                "n_target": mt,
                "block": block,
                "repeats": repeats,
                "median_seconds": statistics.median(timings),
                "min_seconds": min(timings),
                "max_seconds": max(timings),
                "empirical_mmd": value,
                "complete_kernel_pair_count": metrics["complete_kernel_pair_count"],
                "added_target_ate_half_width": metrics["added_target_ate_half_width"],
            })
    return {
        "experiment": "CT-EXP-017-runtime-benchmark",
        "seed": seed,
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        "block": block,
        "rows": rows,
        "limitations": [
            "Synthetic timing benchmark on the GitHub-hosted runner only.",
            "Timing is not a portable performance guarantee.",
            "Peak resident memory is not directly measured; blockwise working memory is bounded by the configured block and sample dimension.",
            "No interval coverage or formal 1000-replicate experiment is performed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("ct_exp017_runtime_benchmark.json"))
    args = parser.parse_args()
    result = benchmark(args.repeats, args.seed, args.block)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
