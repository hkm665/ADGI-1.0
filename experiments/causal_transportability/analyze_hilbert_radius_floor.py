#!/usr/bin/env python3
"""Reproduce the analytic Hilbert empirical-Bernstein radius-floor sensitivity grid.

This is deterministic algebra only. It does not run a pilot, alter the frozen
candidate, or provide coverage evidence.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Iterable


THEOREM_LAMBDA_MAX = 0.8


def radius_floor(
    *, alpha: float, n: int, bound: float, smoothness: float, c1: float
) -> float:
    """Universal log-term lower bound for one domain's radius."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if n <= 0:
        raise ValueError("n must be positive")
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError("bound must be finite and positive")
    if not math.isfinite(smoothness) or smoothness <= 0.0:
        raise ValueError("smoothness must be finite and positive")
    if not math.isfinite(c1) or not 0.0 < c1 <= THEOREM_LAMBDA_MAX:
        raise ValueError("c1 must lie in (0, 0.8], the theorem's lambda range")
    return smoothness * 4.0 * bound * math.log(2.0 / alpha) / (n * c1)


def sensitivity_grid(
    *,
    alpha: float = 0.0125,
    n: int = 512,
    bound: float = 1.0,
    smoothness: float = 1.0,
    beta: float = 0.20,
    caps: Iterable[float] = (0.5, 0.75, 0.8),
) -> list[dict[str, float]]:
    """Return one-domain, two-domain MMD, and ATE-expansion floors."""
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be finite and non-negative")
    rows = []
    for c1 in caps:
        one_domain = radius_floor(
            alpha=alpha, n=n, bound=bound, smoothness=smoothness, c1=float(c1)
        )
        two_domain = 2.0 * one_domain
        ate_expansion = beta * two_domain
        rows.append(
            {
                "c1": float(c1),
                "one_domain_radius_floor": one_domain,
                "two_domain_mmd_radius_floor": two_domain,
                "beta_scaled_ate_one_sided_expansion_floor": ate_expansion,
                "corresponding_interval_width_contribution": 2.0 * ate_expansion,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.0125)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--bound", type=float, default=1.0)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.20)
    parser.add_argument("--caps", type=float, nargs="+", default=[0.5, 0.75, 0.8])
    args = parser.parse_args()
    print(
        json.dumps(
            sensitivity_grid(
                alpha=args.alpha,
                n=args.n,
                bound=args.bound,
                smoothness=args.smoothness,
                beta=args.beta,
                caps=args.caps,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
