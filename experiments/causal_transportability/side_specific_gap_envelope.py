"""Side-specific spectral-gap envelopes for a controlled block-diagonal fixture.

Research-only deterministic diagnostic. The side-specific bounds are used only
for independent lower/upper 2x2 couplings (or their block-diagonal union).
They are not asserted for arbitrary perturbations with cross-coupling terms.
"""
from __future__ import annotations

import math


def exact_two_level_angle(epsilon: float, gap: float) -> float:
    """Return the exact principal angle for [[0,e],[e,gap]]."""
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    if not math.isfinite(gap) or gap <= 0.0:
        raise ValueError("gap must be finite and positive")
    return 0.5 * math.atan2(2.0 * epsilon, gap)


def side_specific_sine_envelope(epsilon: float, gap: float) -> dict:
    """Return the clipped DK-style comparison envelope for one isolated side."""
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    if not math.isfinite(gap) or gap <= 0.0:
        raise ValueError("gap must be finite and positive")
    available = epsilon < gap
    raw = epsilon / (gap - epsilon) if available else None
    clipped = min(1.0, raw) if raw is not None else None
    return {
        "available": available,
        "raw_bound": raw,
        "sine_bound": clipped,
        "nontrivial": bool(clipped is not None and clipped < 1.0),
    }


def run_side_specific_gap_envelope_sweep(
    left_gap: float = 1.0,
    right_gap: float = 0.5,
    gap_fractions: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8),
) -> dict:
    """Compare exact angles and side-specific vs common-min-gap envelopes."""
    if not math.isfinite(left_gap) or left_gap <= 0.0:
        raise ValueError("left_gap must be finite and positive")
    if not math.isfinite(right_gap) or right_gap <= 0.0:
        raise ValueError("right_gap must be finite and positive")
    if not gap_fractions:
        raise ValueError("at least one gap fraction is required")
    if any(not math.isfinite(x) or x < 0.0 or x >= 1.0 for x in gap_fractions):
        raise ValueError("gap fractions must be finite and in [0, 1)")

    min_gap = min(left_gap, right_gap)
    rows = []
    for fraction in gap_fractions:
        epsilon = fraction * min_gap
        left_angle = exact_two_level_angle(epsilon, left_gap)
        right_angle = exact_two_level_angle(epsilon, right_gap)
        left_bound = side_specific_sine_envelope(epsilon, left_gap)
        right_bound = side_specific_sine_envelope(epsilon, right_gap)
        common_bound = side_specific_sine_envelope(epsilon, min_gap)
        rows.append({
            "gap_fraction_of_minimum": fraction,
            "epsilon": epsilon,
            "left_gap": left_gap,
            "right_gap": right_gap,
            "left_exact_angle_radians": left_angle,
            "right_exact_angle_radians": right_angle,
            "left_observed_sine": math.sin(left_angle),
            "right_observed_sine": math.sin(right_angle),
            "left_side_bound": left_bound,
            "right_side_bound": right_bound,
            "common_min_gap_bound": common_bound,
            "left_within_side_bound": (
                None if left_bound["sine_bound"] is None
                else math.sin(left_angle) <= left_bound["sine_bound"] + 1e-14
            ),
            "right_within_side_bound": (
                None if right_bound["sine_bound"] is None
                else math.sin(right_angle) <= right_bound["sine_bound"] + 1e-14
            ),
            "left_side_more_informative_than_common": bool(
                left_bound["nontrivial"] and not common_bound["nontrivial"]
            ),
        })
    return {
        "status": "NON_FORMAL_BLOCK_DIAGONAL_ANALYTIC_COMPARISON",
        "left_gap": left_gap,
        "right_gap": right_gap,
        "common_minimum_gap": min_gap,
        "assumptions": [
            "Each side is an independent two-level coupling between the target eigenspace and one external eigendirection.",
            "The two-sided case is the block-diagonal union of those independent couplings.",
            "No cross-coupling between the lower and upper external directions is present.",
            "The clipped epsilon/(gap-epsilon) quantity is a Davis-Kahan-style comparison envelope, not a certified numerical residual bound.",
        ],
        "record_count": len(rows),
        "records": rows,
    }
