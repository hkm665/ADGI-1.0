"""Streaming/blockwise prototype for Hilbert EB MMD without full Gram storage.

Research-only prototype. The preregistered CT-EXP-018 runner continues to use
the frozen Gram implementation until equivalence and scaling are separately reviewed.
"""
from __future__ import annotations

import math
import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import rbf_gram


def hilbert_empirical_bernstein_from_features(
    features: np.ndarray,
    alpha: float,
    *,
    bandwidth: float,
    bound: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Compute one domain's predictable-lambda EB ball using kernel rows only.

    Input order is the observation order used by the predictable process. It
    must be fixed independently of feature values; this routine deliberately
    does not sort observations or claim permutation-invariant output.
    """
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("features must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(x)):
        raise ValueError("features must be finite")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    if bound != 1.0:
        raise ValueError("normalized RBF feature map currently requires bound=1")
    if not 0.0 < c1 <= 0.8 or not 0.0 < c2 <= 1.0:
        raise ValueError("require c1 in (0, 0.8] and c2 in (0, 1]")

    n = x.shape[0]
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
        lam = min(raw_lambda, c1)
        if not (0.0 < lam <= 0.8):
            raise ArithmeticError("predictable weight escaped theorem domain")

        if t == 0:
            inner_prev = 0.0
            residual = 1.0
        else:
            kernel_row = rbf_gram(x[t:t + 1], x[:t], bandwidth=bandwidth).reshape(-1)
            inner_prev = float(np.dot(weighted_coeff[:t], kernel_row))
            residual = float(1.0 - 2.0 * inner_prev + mean_norm_sq)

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
            + lam * lam
        ) / (new_total * new_total)
        min_raw_mean_norm_sq = min(min_raw_mean_norm_sq, float(new_mean_norm_sq))
        if new_mean_norm_sq < -1e-9:
            raise ArithmeticError(f"materially negative weighted RKHS mean norm square: {new_mean_norm_sq}")
        if new_mean_norm_sq < 0.0:
            mean_norm_clip_count += 1
            mean_norm_sq = 0.0
        else:
            mean_norm_sq = float(new_mean_norm_sq)

        lambdas[t] = lam
        residual_sq[t] = residual
        weighted_coeff[:t] *= cumulative_lambda / new_total
        weighted_coeff[t] = lam / new_total
        cumulative_lambda = new_total
        residual_sum += residual

    psi = -np.log1p(-lambdas) - lambdas
    radius = (
        float(np.dot(psi, residual_sq)) / (4.0 * bound)
        + 4.0 * bound * log_term
    ) / cumulative_lambda

    return {
        "weights": weighted_coeff.copy(),
        "lambdas": lambdas,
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
    }


def hilbert_empirical_bernstein_mmd_streaming(
    source_features: np.ndarray,
    target_features: np.ndarray,
    alpha_mmd: float,
    *,
    bandwidth: float,
    block_size: int = 128,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Two-domain MMD upper bound; only a source-by-block cross Gram is resident.

    Within each domain, caller-supplied row order is preserved and must be
    chosen independently of observed feature values. block_size changes
    only cross-Gram accumulation partitioning, not observation order.
    """
    xs = np.asarray(source_features, dtype=float)
    xt = np.asarray(target_features, dtype=float)
    if xs.ndim != 2 or xt.ndim != 2 or xs.shape[1] != xt.shape[1]:
        raise ValueError("source and target features must be 2D with matching dimensions")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not 0.0 < alpha_mmd < 1.0:
        raise ValueError("alpha_mmd must lie strictly between zero and one")

    alpha_domain = alpha_mmd / 2.0
    source = hilbert_empirical_bernstein_from_features(
        xs, alpha_domain, bandwidth=bandwidth, c1=c1, c2=c2
    )
    target = hilbert_empirical_bernstein_from_features(
        xt, alpha_domain, bandwidth=bandwidth, c1=c1, c2=c2
    )

    cross_inner = 0.0
    for start in range(0, len(xt), block_size):
        stop = min(start + block_size, len(xt))
        cross_block = rbf_gram(xs, xt[start:stop], bandwidth=bandwidth)
        cross_inner += float(
            source["weights"] @ cross_block @ target["weights"][start:stop]
        )

    center_squared_raw = (
        source["weighted_mean_norm_sq"]
        + target["weighted_mean_norm_sq"]
        - 2.0 * cross_inner
    )
    if center_squared_raw < -1e-8:
        raise ArithmeticError(f"negative streaming weighted RKHS distance square: {center_squared_raw}")
    center_clipped = center_squared_raw < 0.0
    center = math.sqrt(max(0.0, center_squared_raw))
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
        "cross_block_size": block_size,
    }
