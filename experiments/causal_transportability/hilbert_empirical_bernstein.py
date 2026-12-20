"""Hilbert-space empirical-Bernstein confidence balls for RKHS mean embeddings.

This is an isolated research candidate. It does not replace the EXP-010
McDiarmid production bound.
"""
from __future__ import annotations

import math
import numpy as np


def _validate_gram(gram: np.ndarray) -> np.ndarray:
    g = np.asarray(gram, dtype=float)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] < 1:
        raise ValueError("Gram matrix must be nonempty and square")
    if not np.all(np.isfinite(g)):
        raise ValueError("Gram matrix must contain only finite values")
    if not np.allclose(g, g.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Gram matrix must be symmetric")
    if np.min(np.diag(g)) < -1e-10:
        raise ValueError("Gram diagonal must be nonnegative")
    return g


def hilbert_empirical_bernstein_from_gram(
    gram: np.ndarray,
    alpha: float,
    *,
    bound: float = 1.0,
    smoothness: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Return weighted RKHS mean and Corollary-1 radius from a Gram matrix.

    The observation order is the row/column order supplied by the caller and
    must have been fixed independently of feature values. For a Hilbert space,
    smoothness=1. The predictable lambda_t uses only residuals through t-1.
    """
    g = _validate_gram(gram)
    n = g.shape[0]
    try:
        alpha, bound, smoothness, c1, c2 = (
            float(alpha), float(bound), float(smoothness), float(c1), float(c2)
        )
    except (TypeError, ValueError, OverflowError):
        raise ValueError("alpha, bound, smoothness, c1, and c2 must be numeric scalars") from None
    if not all(np.isfinite(value) for value in (alpha, bound, smoothness, c1, c2)):
        raise ValueError("alpha, bound, smoothness, c1, and c2 must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    if bound <= 0 or smoothness <= 0:
        raise ValueError("bound and smoothness must be positive")
    if not 0.0 < c1 <= 0.8 or not 0.0 < c2 <= 1.0:
        raise ValueError("require c1 in (0, 0.8] and c2 in (0, 1]")
    if np.max(np.diag(g)) > bound * bound + 1e-9:
        raise ValueError("Gram diagonal violates the declared feature-norm bound")

    raw_lambdas = np.empty(n, dtype=float)
    lambdas = np.empty(n, dtype=float)
    residual_sq = np.empty(n, dtype=float)
    weighted_coeff = np.empty(n, dtype=float)
    cumulative_lambda = 0.0
    mean_norm_sq = 0.0
    residual_sum = 0.0
    residual_clip_count = 0
    min_raw_residual_sq = float("inf")
    mean_norm_clip_count = 0
    min_raw_mean_norm_sq = float("inf")
    log_term = math.log(2.0 / alpha)

    for t in range(n):
        variance_hat_prev = (c2 * bound * bound + residual_sum) / (t + 1.0)
        raw_lambda = math.sqrt(
            2.0 * (4.0 * bound) ** 2 * log_term
            / (variance_hat_prev * n)
        )
        raw_lambdas[t] = raw_lambda
        lam = min(raw_lambda, c1)
        if not (0.0 < lam <= 0.8):
            raise ArithmeticError("predictable weight escaped theorem domain")

        if t == 0:
            inner_prev = 0.0
            residual = float(g[t, t])
        else:
            previous_coeff = weighted_coeff[:t]
            cross = g[t, :t]
            inner_prev = float(np.dot(previous_coeff, cross))
            residual = float(g[t, t] - 2.0 * inner_prev + mean_norm_sq)

        min_raw_residual_sq = min(min_raw_residual_sq, residual)
        if residual < -1e-9:
            raise ArithmeticError(f"materially negative RKHS residual square: {residual}")
        if residual < 0.0:
            residual_clip_count += 1
            residual = 0.0

        new_total = cumulative_lambda + lam
        new_mean_norm_sq = (
            cumulative_lambda * cumulative_lambda * mean_norm_sq
            + 2.0 * lam * cumulative_lambda * inner_prev
            + lam * lam * float(g[t, t])
        ) / (new_total * new_total)

        lambdas[t] = lam
        residual_sq[t] = residual
        weighted_coeff[:t] *= cumulative_lambda / new_total
        weighted_coeff[t] = lam / new_total
        cumulative_lambda = new_total
        min_raw_mean_norm_sq = min(min_raw_mean_norm_sq, float(new_mean_norm_sq))
        if new_mean_norm_sq < -1e-9:
            raise ArithmeticError(f"materially negative weighted RKHS mean norm square: {new_mean_norm_sq}")
        if new_mean_norm_sq < 0.0:
            mean_norm_clip_count += 1
            mean_norm_sq = 0.0
        else:
            mean_norm_sq = float(new_mean_norm_sq)
        residual_sum += residual

    psi = -np.log1p(-lambdas) - lambdas
    radius = smoothness * (
        float(np.dot(psi, residual_sq)) / (4.0 * bound)
        + 4.0 * bound * log_term
    ) / cumulative_lambda
    if not np.isfinite(radius) or not np.all(np.isfinite(weighted_coeff)):
        raise ArithmeticError("confidence radius and weights must remain finite")
    if np.any(weighted_coeff < 0.0) or not np.isclose(weighted_coeff.sum(), 1.0):
        raise ArithmeticError("weighted RKHS mean coefficients must form a probability vector")

    return {
        "weights": weighted_coeff.copy(),
        "lambdas": lambdas,
        "raw_lambdas": raw_lambdas,
        "residual_sq": residual_sq,
        "weighted_mean_norm_sq": mean_norm_sq,
        "residual_clip_count": residual_clip_count,
        "min_raw_residual_sq": float(min_raw_residual_sq),
        "mean_norm_clip_count": mean_norm_clip_count,
        "min_raw_mean_norm_sq": float(min_raw_mean_norm_sq),
        "radius": float(radius),
        "n": n,
        "alpha": float(alpha),
        "bound": float(bound),
        "smoothness": float(smoothness),
    }


def _weighted_rkhs_distance_diagnostic(
    source_gram: np.ndarray,
    target_gram: np.ndarray,
    cross_gram: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
) -> tuple[float, float, bool]:
    """Return distance, raw squared distance, and whether roundoff was clipped."""
    ss = _validate_gram(source_gram)
    tt = _validate_gram(target_gram)
    st = np.asarray(cross_gram, dtype=float)
    ws = np.asarray(source_weights, dtype=float)
    wt = np.asarray(target_weights, dtype=float)
    if st.shape != (ss.shape[0], tt.shape[0]):
        raise ValueError("cross Gram dimensions do not match source/target samples")
    if ws.shape != (ss.shape[0],) or wt.shape != (tt.shape[0],):
        raise ValueError("weight dimensions do not match sample sizes")
    if not np.all(np.isfinite(st)) or not np.all(np.isfinite(ws)) or not np.all(np.isfinite(wt)):
        raise ValueError("cross Gram and weights must be finite")
    if np.any(ws < 0) or np.any(wt < 0):
        raise ValueError("weights must be nonnegative")
    if not np.isclose(ws.sum(), 1.0) or not np.isclose(wt.sum(), 1.0):
        raise ValueError("each weight vector must sum to one")
    squared = float(ws @ ss @ ws + wt @ tt @ wt - 2.0 * ws @ st @ wt)
    if squared < -1e-8:
        raise ArithmeticError(f"negative squared weighted RKHS distance: {squared}")
    clipped = squared < 0.0
    return math.sqrt(max(0.0, squared)), squared, clipped


def weighted_rkhs_distance_from_grams(
    source_gram: np.ndarray,
    target_gram: np.ndarray,
    cross_gram: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
) -> float:
    """Distance between two weighted feature means, using three Gram blocks."""
    distance, _, _ = _weighted_rkhs_distance_diagnostic(
        source_gram, target_gram, cross_gram, source_weights, target_weights
    )
    return distance


def hilbert_empirical_bernstein_mmd(
    source_gram: np.ndarray,
    target_gram: np.ndarray,
    cross_gram: np.ndarray,
    alpha_mmd: float,
    *,
    bound: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Two-domain MMD upper bound with a union-bound alpha split."""
    if not 0.0 < alpha_mmd < 1.0:
        raise ValueError("alpha_mmd must lie strictly between zero and one")
    alpha_domain = alpha_mmd / 2.0
    source = hilbert_empirical_bernstein_from_gram(
        source_gram, alpha_domain, bound=bound, c1=c1, c2=c2
    )
    target = hilbert_empirical_bernstein_from_gram(
        target_gram, alpha_domain, bound=bound, c1=c1, c2=c2
    )
    center, center_squared_raw, center_clipped = _weighted_rkhs_distance_diagnostic(
        source_gram, target_gram, cross_gram,
        source["weights"], target["weights"],
    )
    upper = center + source["radius"] + target["radius"]
    return {
        "weighted_empirical_mmd": center,
        "weighted_center_squared_raw": center_squared_raw,
        "weighted_center_clipped": center_clipped,
        "source_radius": source["radius"],
        "target_radius": target["radius"],
        "mmd_upper": float(upper),
        "alpha_mmd": float(alpha_mmd),
        "alpha_source": alpha_domain,
        "alpha_target": alpha_domain,
        "source": source,
        "target": target,
        "source_residual_clip_count": source["residual_clip_count"],
        "target_residual_clip_count": target["residual_clip_count"],
    }



def _rbf_from_direct_differences(a_row: np.ndarray, b_rows: np.ndarray, bandwidth: float) -> np.ndarray:
    """Evaluate RBF values from direct differences without squaring overflow."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        delta = b_rows - a_row
        scaled = delta / bandwidth
        # If subtraction overflowed, scale operands first. This also handles
        # opposite-sign coordinates near the float limit when bandwidth is large.
        bad = ~np.all(np.isfinite(scaled), axis=1)
        if np.any(bad):
            scaled[bad] = b_rows[bad] / bandwidth - a_row / bandwidth

        max_abs = np.max(np.abs(scaled), axis=1)
        ratios = np.zeros_like(scaled)
        nonzero = max_abs > 0.0
        ratios[nonzero] = scaled[nonzero] / max_abs[nonzero, None]
        scaled_norm = max_abs * np.sqrt(np.einsum("ij,ij->i", ratios, ratios))
        # exp(-z^2/2) is below the smallest useful float once z is this large.
        values = np.zeros(len(b_rows), dtype=float)
        safe = np.isfinite(scaled_norm) & (scaled_norm < 40.0)
        values[safe] = np.exp(-0.5 * scaled_norm[safe] * scaled_norm[safe])
        values[scaled_norm == 0.0] = 1.0
    return values


def rbf_gram(x: np.ndarray, y: np.ndarray | None = None, *, bandwidth: float) -> np.ndarray:
    """Build an RBF Gram block; for this normalized kernel, k(x,x)=1."""
    a = np.asarray(x, dtype=float)
    b = a if y is None else np.asarray(y, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("RBF inputs must be 2-D with equal feature dimensions")
    if len(a) < 1 or len(b) < 1 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("RBF inputs must be nonempty and finite")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    with np.errstate(over="ignore", invalid="ignore"):
        a_norm = np.sum(a * a, axis=1)[:, None]
        b_norm = np.sum(b * b, axis=1)[None, :]
        cross = a @ b.T
        distance_sq = a_norm + b_norm - 2.0 * cross
        np.maximum(distance_sq, 0.0, out=distance_sq)

    # The norm-expansion identity is fast but can catastrophically cancel when
    # coordinates share a large offset. It can also overflow for finite but
    # very large coordinates. Recompute ill-conditioned pairs from direct
    # differences, scaling before squaring so the bandwidth controls overflow.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        scaled_distance = np.sqrt(distance_sq) / bandwidth
        gram = np.exp(-0.5 * scaled_distance * scaled_distance)

    sqrt_eps = math.sqrt(np.finfo(float).eps)
    for row in range(len(a)):
        scale_row = a_norm[row, 0] + b_norm[0] + 2.0 * np.abs(cross[row])
        suspect = (
            ~np.isfinite(distance_sq[row])
            | ~np.isfinite(scale_row)
            | (distance_sq[row] <= sqrt_eps * scale_row)
        )
        suspect_cols = np.flatnonzero(suspect)
        if suspect_cols.size:
            gram[row, suspect_cols] = _rbf_from_direct_differences(
                a[row], b[suspect_cols], bandwidth
            )
    if y is None:
        # The normalized RBF kernel has k(x, x)=1 exactly. Enforce the
        # mathematical diagonal instead of retaining cancellation error.
        np.fill_diagonal(gram, 1.0)
    return gram
