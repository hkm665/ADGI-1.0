"""Utilities for the separately scoped CT-EXP-017 MMD scaling extension.

This module deliberately does not alter the frozen EXP-010 primary runner.
"""
from __future__ import annotations

import numpy as np


def nested_subsample_indices(n_population: int, max_sizes: list[int], seed: int) -> dict[int, np.ndarray]:
    """Return nested, value-independent index prefixes for prespecified sample caps."""
    if n_population < 1 or not max_sizes:
        raise ValueError("population size and sample caps must be nonempty")
    sizes = sorted(set(int(n) for n in max_sizes))
    if sizes[0] < 1 or sizes[-1] > n_population:
        raise ValueError("sample caps must lie within the population")
    permutation = np.random.default_rng(seed).permutation(n_population)
    return {size: permutation[:size].copy() for size in sizes}


def mmd_scaling_metrics(n_source: int, n_target: int, alpha: float = 0.025,
                        kappa: float = 1.0, effect_norm_bound: float = 0.20) -> dict:
    """Exact McDiarmid correction and complete-kernel pair-count proxy."""
    if n_source < 1 or n_target < 1:
        raise ValueError("sample sizes must be positive")
    if not 0.0 < alpha < 1.0 or kappa <= 0 or effect_norm_bound < 0:
        raise ValueError("invalid confidence/kernel/effect-norm input")
    log_term = np.sqrt(2.0 * np.log(2.0 / alpha))
    c_s = kappa * (1.0 + log_term) / np.sqrt(n_source)
    c_t = kappa * (1.0 + log_term) / np.sqrt(n_target)
    # Three complete Gram sums: source-source, target-target, source-target.
    pair_count = n_source * n_source + n_target * n_target + n_source * n_target
    return {
        "n_source": int(n_source),
        "n_target": int(n_target),
        "source_correction": float(c_s),
        "target_correction": float(c_t),
        "total_mmd_correction": float(c_s + c_t),
        "added_target_ate_half_width": float(effect_norm_bound * (c_s + c_t)),
        "complete_kernel_pair_count": int(pair_count),
    }


def scaling_caps(n_source: int, n_target: int) -> list[tuple[int, int]]:
    """Prespecified nested caps, deduplicated and bounded by available samples."""
    caps = (512, 1024, 2048)
    pairs = [(min(n_source, n), min(n_target, n)) for n in caps]
    pairs.append((n_source, n_target))
    return list(dict.fromkeys(pairs))
