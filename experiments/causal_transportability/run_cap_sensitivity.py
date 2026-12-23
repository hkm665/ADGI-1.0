"""Non-formal cap-hit sensitivity diagnostic for the Hilbert EB MMD candidate.

The experiment varies parent size, independently randomized observation order,
and the predictable-weight tuning parameters. It is an engineering diagnostic,
not a coverage study or an adoption decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import (
    hilbert_empirical_bernstein_from_gram,
    hilbert_empirical_bernstein_mmd,
    rbf_gram,
)
from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD,
    SCENARIOS,
    draw_replicate,
)


def _cap_summary(result: dict, cap: float) -> dict:
    raw = np.asarray(result["raw_lambdas"], dtype=float)
    flags = raw >= cap - 1e-12
    runs = []
    current = 0
    for hit in flags:
        if hit:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return {
        "cap_hit_fraction": float(np.mean(flags)),
        "cap_hit_count": int(np.count_nonzero(flags)),
        "cap_hit_run_count": len(runs),
        "max_cap_hit_run": max(runs, default=0),
        "raw_lambda_first": float(raw[0]),
        "raw_lambda_median": float(np.median(raw)),
        "raw_lambda_p90": float(np.quantile(raw, 0.90)),
        "raw_lambda_max": float(np.max(raw)),
        "radius": float(result["radius"]),
    }


def run_cap_sensitivity(
    *,
    seed: int = 20261220,
    source_size_grid: tuple[int, ...] = (512, 700, 1024, 1536),
    target_size: int = 2816,
    seed_offsets: tuple[int, ...] = (0, 1_000_003),
    order_replicates: int = 2,
    c1_grid: tuple[float, ...] = (0.5, 0.8),
    c2_grid: tuple[float, ...] = (0.125, 0.5),
) -> dict:
    """Measure cap frequency/run lengths under size and order perturbations.

    Permutations are generated from an independent RNG stream, before any
    Gram-derived quantity is inspected. Permutation zero is identity; later
    permutations are deterministic shuffles.
    """
    if not source_size_grid or min(source_size_grid) < 64:
        raise ValueError("source sizes must be nonempty and at least 64")
    if tuple(sorted(set(source_size_grid))) != source_size_grid:
        raise ValueError("source sizes must be unique and strictly increasing")
    if target_size < max(source_size_grid):
        raise ValueError("target_size must be at least the largest source size")
    if not seed_offsets or order_replicates < 1:
        raise ValueError("at least one seed offset and order replicate are required")
    if not c1_grid or any(not 0.0 < value <= 0.8 for value in c1_grid):
        raise ValueError("c1 values must lie in (0, 0.8]")
    if not c2_grid or any(not 0.0 < value <= 1.0 for value in c2_grid):
        raise ValueError("c2 values must lie in (0, 1]")

    records = []
    config = dict(SCENARIOS["severe_small_source"])
    config["n_source"] = max(source_size_grid)
    config["n_target"] = target_size

    for seed_index, offset in enumerate(seed_offsets):
        data_seed = seed + offset + 88_000_000
        source, target, _, _ = draw_replicate(data_seed, config, 1.0)
        if len(source) != max(source_size_grid) or len(target) != target_size:
            raise RuntimeError("generated parent sizes do not match requested sizes")

        target_membership = np.arange(len(target), dtype=np.int64)
        target_membership_hash = hashlib.sha256(target_membership.tobytes()).hexdigest()
        for order_index in range(order_replicates):
            order_seed = seed + offset + 91_000_000 + order_index * 10_007
            target_order_rng = np.random.default_rng(order_seed)
            target_order = (
                target_membership.copy()
                if order_index == 0
                else target_order_rng.permutation(target_membership)
            )
            ordered_target = target[target_order]
            full_target_gram = rbf_gram(ordered_target, bandwidth=1.0)

            target_cache = {}
            for c1 in c1_grid:
                for c2 in c2_grid:
                    target_result = hilbert_empirical_bernstein_from_gram(
                        full_target_gram, ALPHA_MMD / 2.0,
                        bound=1.0, c1=c1, c2=c2,
                    )
                    target_cache[(c1, c2)] = _cap_summary(target_result, c1)

            for n_source in source_size_grid:
                # Fix membership before randomizing order within that subset.
                source_membership = np.arange(n_source, dtype=np.int64)
                source_membership_hash = hashlib.sha256(source_membership.tobytes()).hexdigest()
                source_order_rng = np.random.default_rng(
                    np.random.SeedSequence([seed, offset, 92_000_000, n_source, order_index])
                )
                source_order = (
                    source_membership.copy()
                    if order_index == 0
                    else source_order_rng.permutation(source_membership)
                )
                ordered_source = source[source_order]
                kss = rbf_gram(ordered_source, bandwidth=1.0)
                kst = rbf_gram(ordered_source, ordered_target, bandwidth=1.0)
                source_order_hash = hashlib.sha256(source_order.tobytes()).hexdigest()
                target_order_hash = hashlib.sha256(target_order.tobytes()).hexdigest()
                for c1 in c1_grid:
                    for c2 in c2_grid:
                        result = hilbert_empirical_bernstein_mmd(
                            kss, full_target_gram, kst, ALPHA_MMD,
                            bound=1.0, c1=c1, c2=c2,
                        )
                        records.append({
                            "seed_index": seed_index,
                            "data_seed": data_seed,
                            "order_index": order_index,
                            "order_seed": order_seed,
                            "order_policy": "identity" if order_index == 0 else "within_fixed_membership_random_permutation",
                            "source_membership_sha256": source_membership_hash,
                            "target_membership_sha256": target_membership_hash,
                            "source_order_sha256": source_order_hash,
                            "target_order_sha256": target_order_hash,
                            "n_source": n_source,
                            "n_target": target_size,
                            "c1": c1,
                            "c2": c2,
                            "source": _cap_summary(result["source"], c1),
                            "target": target_cache[(c1, c2)],
                            "weighted_empirical_mmd": float(result["weighted_empirical_mmd"]),
                            "source_radius": float(result["source_radius"]),
                            "target_radius": float(result["target_radius"]),
                            "mmd_upper": float(result["mmd_upper"]),
                            "status": "ENGINEERING_CAP_SENSITIVITY_NOT_COVERAGE_EVIDENCE",
                        })

    return {
        "status": "ENGINEERING_CAP_SENSITIVITY_NOT_COVERAGE_EVIDENCE",
        "seed": seed,
        "source_size_grid": list(source_size_grid),
        "target_size": target_size,
        "seed_offsets": list(seed_offsets),
        "order_replicates": order_replicates,
        "c1_grid": list(c1_grid),
        "c2_grid": list(c2_grid),
        "record_count": len(records),
        "records": records,
        "limitations": [
            "Synthetic severe-small-source Gaussian DGP only.",
            "For each source size, sample membership is fixed before within-subset order permutation.",
            "Target membership is fixed across orders; only target observation order changes.",
            "Membership and order hashes permit paired-order identity checks.",
            "Observation permutations are generated independently of feature values.",
            "Cap-hit frequency and run length are diagnostics, not coverage guarantees.",
            "No candidate adoption or production change follows from this experiment.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ct_exp018/cap_sensitivity.json"))
    args = parser.parse_args()
    result = run_cap_sensitivity(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "record_count": result["record_count"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
