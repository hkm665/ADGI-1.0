"""Research prototype for conditional finite-parent sampling via martingale differences.

Given a fixed finite population of bounded Hilbert feature vectors and a
uniform random permutation, each draw minus the mean of the remaining
population is a bounded martingale difference. This module constructs its
Gram matrix and applies the existing Hilbert empirical-Bernstein core with
bound 2B, then adds a deterministic finite-parent drift correction.

This is NOT wired into CT-EXP-018 or its preregistered candidate.
"""
from __future__ import annotations

import math
import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import (
    hilbert_empirical_bernstein_from_gram,
)


def finite_population_martingale_confidence_ball(
    parent_gram: np.ndarray,
    selected_indices: np.ndarray,
    alpha: float,
    *,
    bound: float = 1.0,
    smoothness: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Bound a weighted sample mean's distance to a fixed finite-parent mean.

    The selected indices must be distinct and in uniformly random order,
    independent of the fixed parent feature values. The caller supplies the
    genuine parent Gram matrix K. For draw t (zero-based), let m_t be the
    mean of the parent units remaining immediately before that draw, and
    Y_t = X_t - m_t. Then E[Y_t | past, parent] = 0 and ||Y_t|| <= 2B.

    The returned radius is the Hilbert EB radius for Y_t (the theorem's B is
    2*bound) plus the pathwise drift envelope
        sum_t w_t * 2*bound*t/N.
    """
    gram = np.asarray(parent_gram, dtype=float)
    indices = np.asarray(selected_indices)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] < 1:
        raise ValueError("parent_gram must be a nonempty square matrix")
    if not np.all(np.isfinite(gram)) or not np.allclose(
        gram, gram.T, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("parent_gram must be finite and symmetric")
    if not math.isfinite(float(bound)) or bound <= 0.0:
        raise ValueError("bound must be finite and positive")
    if np.max(np.diag(gram)) > float(bound) ** 2 + 1e-9:
        raise ValueError("parent Gram diagonal violates the feature norm bound")
    if indices.ndim != 1 or indices.size < 1:
        raise ValueError("selected_indices must be a nonempty vector")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("selected_indices must contain integers")
    indices = indices.astype(int, copy=False)
    n_parent = gram.shape[0]
    if np.any(indices < 0) or np.any(indices >= n_parent):
        raise ValueError("selected index is outside the parent population")
    if np.unique(indices).size != indices.size:
        raise ValueError("sampling without replacement requires distinct indices")

    n_draws = indices.size
    y_coeff = np.zeros((n_draws, n_parent), dtype=float)
    drift_coeff = np.zeros_like(y_coeff)
    parent_mean_coeff = np.full(n_parent, 1.0 / n_parent)
    remaining = np.ones(n_parent, dtype=bool)

    for t, index in enumerate(indices):
        remaining_count = int(np.count_nonzero(remaining))
        if remaining_count == 0 or not remaining[index]:
            raise ValueError("selected order is not a valid without-replacement draw")
        remaining_coeff = remaining.astype(float) / remaining_count
        draw_coeff = np.zeros(n_parent, dtype=float)
        draw_coeff[index] = 1.0
        y_coeff[t] = draw_coeff - remaining_coeff
        drift_coeff[t] = remaining_coeff - parent_mean_coeff
        remaining[index] = False

    # Y_t = A_t phi(parent), delta_t = (m_t - mu_N) = D_t phi(parent).
    y_gram = y_coeff @ gram @ y_coeff.T
    drift_gram = drift_coeff @ gram @ drift_coeff.T
    y_gram = 0.5 * (y_gram + y_gram.T)
    drift_sq = np.diag(drift_gram)
    if np.min(drift_sq) < -1e-9:
        raise ArithmeticError("materially negative finite-parent drift norm square")
    drift_norms = np.sqrt(np.maximum(drift_sq, 0.0))

    # Each Y_t is a difference of two vectors with norm at most B.
    martingale = hilbert_empirical_bernstein_from_gram(
        y_gram,
        alpha,
        bound=2.0 * float(bound),
        smoothness=smoothness,
        c1=c1,
        c2=c2,
    )
    weights = martingale["weights"]
    weighted_drift_coeff = weights @ drift_coeff
    exact_weighted_drift_sq = float(
        weighted_drift_coeff @ gram @ weighted_drift_coeff
    )
    if exact_weighted_drift_sq < -1e-8:
        raise ArithmeticError("materially negative weighted drift norm square")
    exact_weighted_drift = math.sqrt(max(0.0, exact_weighted_drift_sq))
    drift_envelope = float(
        np.dot(weights, 2.0 * float(bound) * np.arange(n_draws) / n_parent)
    )
    if np.any(drift_norms > 2.0 * float(bound) * np.arange(n_draws) / n_parent + 1e-8):
        raise ArithmeticError("finite-parent pathwise drift envelope was violated")
    if exact_weighted_drift > drift_envelope + 1e-8:
        raise ArithmeticError("weighted finite-parent drift envelope was violated")

    return {
        "martingale_radius": float(martingale["radius"]),
        "drift_envelope": drift_envelope,
        "total_radius_to_parent_mean": float(martingale["radius"] + drift_envelope),
        "exact_weighted_drift_diagnostic": exact_weighted_drift,
        "per_draw_drift_norms": drift_norms,
        "martingale_bound": 2.0 * float(bound),
        "weights": weights,
        "lambdas": martingale["lambdas"],
        "residual_sq": martingale["residual_sq"],
        "martingale_result": martingale,
        "y_gram": y_gram,
    }
