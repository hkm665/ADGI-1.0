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
    rbf_gram,
    weighted_rkhs_distance_from_grams,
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
    diagonal = np.diag(gram)
    if np.min(diagonal) < -1e-10:
        raise ValueError("parent Gram diagonal must be nonnegative")
    if np.max(diagonal) > float(bound) ** 2 + 1e-9:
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

    # The full parent Gram is observed, so the realized weighted drift
    # norm is exactly computable. Add that exact pathwise term to the
    # martingale radius; retain the deterministic envelope as an audit bound.
    return {
        "martingale_radius": float(martingale["radius"]),
        "drift_envelope": drift_envelope,
        "exact_weighted_drift_diagnostic": exact_weighted_drift,
        "drift_correction_method": "EXACT_REALIZED_GRAM_NORM",
        "total_radius_to_parent_mean": float(martingale["radius"] + exact_weighted_drift),
        "total_radius_using_deterministic_envelope": float(martingale["radius"] + drift_envelope),
        "per_draw_drift_norms": drift_norms,
        "martingale_bound": 2.0 * float(bound),
        "weights": weights,
        "lambdas": martingale["lambdas"],
        "residual_sq": martingale["residual_sq"],
        "martingale_result": martingale,
        "y_gram": y_gram,
    }



def finite_population_martingale_mmd(
    source_parent_gram: np.ndarray,
    target_parent_gram: np.ndarray,
    cross_parent_gram: np.ndarray,
    source_selected_indices: np.ndarray,
    target_selected_indices: np.ndarray,
    alpha_mmd: float,
    *,
    bound: float = 1.0,
    smoothness: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Conditional two-domain MMD upper bound for without-replacement subsamples.

    Each domain's ordered selected indices must be a uniform sample without
    replacement, independent of its fixed parent feature values. The three
    Gram blocks must come from one common Hilbert feature map. The two
    conditional confidence budgets are alpha_mmd/2, so a union bound gives
    simultaneous source/target confidence at least 1-alpha_mmd, conditional
    on both fixed parent populations.

    This bounds the distance between the two finite-parent means. It does not
    include uncertainty from sampling either parent population from a larger
    underlying population.
    """
    from experiments.causal_transportability.hilbert_empirical_bernstein import (
        weighted_rkhs_distance_from_grams,
    )

    try:
        alpha_mmd = float(alpha_mmd)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("alpha_mmd must be a numeric scalar") from None
    if not math.isfinite(alpha_mmd) or not 0.0 < alpha_mmd < 1.0:
        raise ValueError("alpha_mmd must be finite and lie strictly between zero and one")

    source_gram = np.asarray(source_parent_gram, dtype=float)
    target_gram = np.asarray(target_parent_gram, dtype=float)
    cross_gram = np.asarray(cross_parent_gram, dtype=float)
    for name, matrix in (("source", source_gram), ("target", target_gram)):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
            raise ValueError(f"{name} parent Gram must be a nonempty square matrix")
    if cross_gram.shape != (source_gram.shape[0], target_gram.shape[0]):
        raise ValueError("cross parent Gram dimensions do not match source and target parents")
    if not np.all(np.isfinite(cross_gram)):
        raise ValueError("cross parent Gram must contain only finite values")

    alpha_domain = alpha_mmd / 2.0
    source = finite_population_martingale_confidence_ball(
        source_gram, source_selected_indices, alpha_domain,
        bound=bound, smoothness=smoothness, c1=c1, c2=c2,
    )
    target = finite_population_martingale_confidence_ball(
        target_gram, target_selected_indices, alpha_domain,
        bound=bound, smoothness=smoothness, c1=c1, c2=c2,
    )

    source_indices = np.asarray(source_selected_indices, dtype=int)
    target_indices = np.asarray(target_selected_indices, dtype=int)
    source_selected_gram = source_gram[np.ix_(source_indices, source_indices)]
    target_selected_gram = target_gram[np.ix_(target_indices, target_indices)]
    selected_cross_gram = cross_gram[np.ix_(source_indices, target_indices)]
    center_distance = weighted_rkhs_distance_from_grams(
        source_selected_gram,
        target_selected_gram,
        selected_cross_gram,
        source["weights"],
        target["weights"],
    )
    upper = (
        center_distance
        + source["total_radius_to_parent_mean"]
        + target["total_radius_to_parent_mean"]
    )
    return {
        "weighted_empirical_mmd": float(center_distance),
        "source_finite_parent_radius": source["total_radius_to_parent_mean"],
        "target_finite_parent_radius": target["total_radius_to_parent_mean"],
        "mmd_upper_to_finite_parent_means": float(upper),
        "alpha_mmd": alpha_mmd,
        "alpha_source": alpha_domain,
        "alpha_target": alpha_domain,
        "source": source,
        "target": target,
        "conditional_scope": "FIXED_FINITE_PARENT_POPULATIONS",
        "outer_parent_sampling_uncertainty_included": False,
    }



def finite_population_martingale_population_mmd(
    source_parent_gram: np.ndarray,
    target_parent_gram: np.ndarray,
    cross_parent_gram: np.ndarray,
    source_selected_indices: np.ndarray,
    target_selected_indices: np.ndarray,
    alpha_mmd: float,
    *,
    bound: float = 1.0,
    smoothness: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
    outer_method: str = "hilbert_eb_exact_shift",
) -> dict:
    """Population-MMD bound for iid parents plus nested random subsamples.

    Within each domain, parent feature vectors must be iid from that domain's
    population, have norm at most bound, and selected indices must be a
    uniform ordered sample without replacement independent of parent values.

    The inner without-replacement step uses martingale EB plus the exact
    realized weighted drift norm. The outer parent-mean step offers two
    alternatives: Hilbert empirical-Bernstein on the iid parent sequence,
    plus the exact observed shift from its weighted mean to the unweighted
    parent mean; or the conservative expectation-plus-McDiarmid radius.
    The two domains need not be mutually independent because all four events
    are combined by a union bound.
    """
    try:
        alpha_mmd = float(alpha_mmd)
        bound = float(bound)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("alpha_mmd and bound must be numeric scalars") from None
    if not math.isfinite(alpha_mmd) or not 0.0 < alpha_mmd < 1.0:
        raise ValueError("alpha_mmd must be finite and lie strictly between zero and one")
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError("bound must be finite and positive")
    if outer_method not in ("hilbert_eb_exact_shift", "mcdiarmid_expectation"):
        raise ValueError("outer_method must be hilbert_eb_exact_shift or mcdiarmid_expectation")

    source_gram = np.asarray(source_parent_gram, dtype=float)
    target_gram = np.asarray(target_parent_gram, dtype=float)
    for name, matrix in (("source", source_gram), ("target", target_gram)):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
            raise ValueError(f"{name} parent Gram must be a nonempty square matrix")

    # Two inner events share alpha_mmd/2; the other half is split across
    # the two outer iid-parent confidence events.
    inner = finite_population_martingale_mmd(
        source_gram,
        target_gram,
        cross_parent_gram,
        source_selected_indices,
        target_selected_indices,
        alpha_mmd / 2.0,
        bound=bound,
        smoothness=smoothness,
        c1=c1,
        c2=c2,
    )
    alpha_outer = alpha_mmd / 4.0

    def outer_radii(gram: np.ndarray) -> dict:
        n = gram.shape[0]
        mcdiarmid = bound / math.sqrt(n) + bound * math.sqrt(
            2.0 * math.log(1.0 / alpha_outer) / n
        )
        parent_eb = hilbert_empirical_bernstein_from_gram(
            gram,
            alpha_outer,
            bound=bound,
            smoothness=smoothness,
            c1=c1,
            c2=c2,
        )
        uniform = np.full(n, 1.0 / n, dtype=float)
        shift_coeff = parent_eb["weights"] - uniform
        shift_sq = float(shift_coeff @ gram @ shift_coeff)
        if shift_sq < -1e-8:
            raise ArithmeticError("materially negative parent weighted-center shift square")
        exact_shift = math.sqrt(max(0.0, shift_sq))
        hilbert_eb = float(parent_eb["radius"] + exact_shift)
        return {
            "mcdiarmid": float(mcdiarmid),
            "hilbert_eb": hilbert_eb,
            "hilbert_eb_radius": float(parent_eb["radius"]),
            "exact_weighted_center_shift": float(exact_shift),
            "parent_eb": parent_eb,
        }

    source_outer_parts = outer_radii(source_gram)
    target_outer_parts = outer_radii(target_gram)
    outer_key = "hilbert_eb" if outer_method == "hilbert_eb_exact_shift" else "mcdiarmid"
    source_outer = source_outer_parts[outer_key]
    target_outer = target_outer_parts[outer_key]
    population_upper = (
        inner["mmd_upper_to_finite_parent_means"] + source_outer + target_outer
    )
    mcdiarmid_upper = (
        inner["mmd_upper_to_finite_parent_means"]
        + source_outer_parts["mcdiarmid"]
        + target_outer_parts["mcdiarmid"]
    )
    hilbert_eb_upper = (
        inner["mmd_upper_to_finite_parent_means"]
        + source_outer_parts["hilbert_eb"]
        + target_outer_parts["hilbert_eb"]
    )
    return {
        "population_mmd_upper": float(population_upper),
        "population_mmd_upper_mcdiarmid": float(mcdiarmid_upper),
        "population_mmd_upper_hilbert_eb_exact_shift": float(hilbert_eb_upper),
        "finite_parent_mmd_upper": inner["mmd_upper_to_finite_parent_means"],
        "source_outer_parent_radius": float(source_outer),
        "target_outer_parent_radius": float(target_outer),
        "source_outer_parent_radius_mcdiarmid": source_outer_parts["mcdiarmid"],
        "target_outer_parent_radius_mcdiarmid": target_outer_parts["mcdiarmid"],
        "source_outer_parent_radius_hilbert_eb": source_outer_parts["hilbert_eb"],
        "target_outer_parent_radius_hilbert_eb": target_outer_parts["hilbert_eb"],
        "source_outer_hilbert_eb_radius": source_outer_parts["hilbert_eb_radius"],
        "target_outer_hilbert_eb_radius": target_outer_parts["hilbert_eb_radius"],
        "source_outer_exact_weighted_center_shift": source_outer_parts["exact_weighted_center_shift"],
        "target_outer_exact_weighted_center_shift": target_outer_parts["exact_weighted_center_shift"],
        "outer_method": outer_method,
        "alpha_mmd": alpha_mmd,
        "alpha_inner_source": alpha_mmd / 4.0,
        "alpha_inner_target": alpha_mmd / 4.0,
        "alpha_outer_source": alpha_outer,
        "alpha_outer_target": alpha_outer,
        "outer_parent_assumption": "IID_WITHIN_DOMAIN_AND_FEATURE_NORM_AT_MOST_BOUND",
        "cross_domain_independence_required": False,
        "inner": inner,
        "source_outer_parent_eb": source_outer_parts["parent_eb"],
        "target_outer_parent_eb": target_outer_parts["parent_eb"],
    }


def full_parent_hilbert_eb_population_mmd_from_grams(
    source_parent_gram: np.ndarray,
    target_parent_gram: np.ndarray,
    cross_parent_gram: np.ndarray,
    alpha_mmd: float,
    *,
    bound: float = 1.0,
    smoothness: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
) -> dict:
    """Bound population MMD directly from the complete iid parent samples.

    This path does not subsample. It computes the unweighted full-parent
    empirical MMD exactly, then bounds each parent mean's distance to its
    population mean using Hilbert empirical-Bernstein plus the exact observed
    shift between the EB-weighted mean and the unweighted parent mean.
    """
    try:
        alpha_mmd = float(alpha_mmd)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("alpha_mmd must be a numeric scalar") from None
    if not math.isfinite(alpha_mmd) or not 0.0 < alpha_mmd < 1.0:
        raise ValueError("alpha_mmd must be finite and lie strictly between zero and one")
    source_gram = np.asarray(source_parent_gram, dtype=float)
    target_gram = np.asarray(target_parent_gram, dtype=float)
    if source_gram.ndim != 2 or source_gram.shape[0] != source_gram.shape[1] or source_gram.shape[0] < 1:
        raise ValueError("source parent Gram must be a nonempty square matrix")
    if target_gram.ndim != 2 or target_gram.shape[0] != target_gram.shape[1] or target_gram.shape[0] < 1:
        raise ValueError("target parent Gram must be a nonempty square matrix")
    cross_gram = np.asarray(cross_parent_gram, dtype=float)
    if cross_gram.shape != (source_gram.shape[0], target_gram.shape[0]):
        raise ValueError("cross parent Gram dimensions do not match source and target parents")
    if not np.all(np.isfinite(cross_gram)):
        raise ValueError("cross parent Gram must contain only finite values")

    alpha_domain = alpha_mmd / 2.0
    source = hilbert_empirical_bernstein_from_gram(
        source_gram, alpha_domain, bound=bound, smoothness=smoothness, c1=c1, c2=c2
    )
    target = hilbert_empirical_bernstein_from_gram(
        target_gram, alpha_domain, bound=bound, smoothness=smoothness, c1=c1, c2=c2
    )
    source_uniform = np.full(source_gram.shape[0], 1.0 / source_gram.shape[0])
    target_uniform = np.full(target_gram.shape[0], 1.0 / target_gram.shape[0])
    source_shift_coeff = source["weights"] - source_uniform
    target_shift_coeff = target["weights"] - target_uniform
    source_shift_sq = float(source_shift_coeff @ source_gram @ source_shift_coeff)
    target_shift_sq = float(target_shift_coeff @ target_gram @ target_shift_coeff)
    if source_shift_sq < -1e-8 or target_shift_sq < -1e-8:
        raise ArithmeticError("materially negative full-parent EB center-shift square")
    source_shift = math.sqrt(max(0.0, source_shift_sq))
    target_shift = math.sqrt(max(0.0, target_shift_sq))
    source_radius = float(source["radius"] + source_shift)
    target_radius = float(target["radius"] + target_shift)
    empirical_mmd = weighted_rkhs_distance_from_grams(
        source_gram,
        target_gram,
        cross_gram,
        source_uniform,
        target_uniform,
    )
    upper = empirical_mmd + source_radius + target_radius
    return {
        "population_mmd_upper": float(upper),
        "full_parent_empirical_mmd": float(empirical_mmd),
        "source_outer_radius": source_radius,
        "target_outer_radius": target_radius,
        "source_hilbert_eb_radius": float(source["radius"]),
        "target_hilbert_eb_radius": float(target["radius"]),
        "source_exact_weighted_center_shift": float(source_shift),
        "target_exact_weighted_center_shift": float(target_shift),
        "alpha_mmd": alpha_mmd,
        "alpha_source": alpha_domain,
        "alpha_target": alpha_domain,
        "method": "FULL_PARENT_UNWEIGHTED_MMD_PLUS_HILBERT_EB_EXACT_CENTER_SHIFT",
        "outer_parent_assumption": "IID_WITHIN_DOMAIN_AND_FEATURE_NORM_AT_MOST_BOUND",
        "cross_domain_independence_required": False,
        "source": source,
        "target": target,
    }



def finite_population_martingale_population_mmd_from_features(
    source_parent_features: np.ndarray,
    target_parent_features: np.ndarray,
    source_selected_indices: np.ndarray,
    target_selected_indices: np.ndarray,
    alpha_mmd: float,
    *,
    bandwidth: float,
    bound: float = 1.0,
    smoothness: float = 1.0,
    c1: float = 0.5,
    c2: float = 0.25,
    outer_method: str = "hilbert_eb_exact_shift",
    max_gram_storage_bytes: int | None = 536870912,
) -> dict:
    """Build full-parent RBF Gram blocks and evaluate the nested-sampling bound.

    The raw feature rows must be iid within each domain for the outer bound.
    The selected indices must be independent uniform ordered samples without
    replacement. The normalized RBF feature map has norm exactly one, so
    bound=1 is the natural setting. The optional storage limit applies to the
    three persistent dense float64 Gram blocks, not temporary kernel-builder
    allocations.
    """
    try:
        alpha_mmd = float(alpha_mmd)
        bound = float(bound)
        bandwidth = float(bandwidth)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("alpha_mmd, bound, and bandwidth must be numeric scalars") from None
    if not math.isfinite(alpha_mmd) or not 0.0 < alpha_mmd < 1.0:
        raise ValueError("alpha_mmd must be finite and lie strictly between zero and one")
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError("bound must be finite and positive")
    if not math.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")

    source = np.asarray(source_parent_features, dtype=float)
    target = np.asarray(target_parent_features, dtype=float)
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("source and target parent features must be 2-D arrays")
    if source.shape[0] < 1 or target.shape[0] < 1 or source.shape[1] != target.shape[1]:
        raise ValueError("parent feature arrays must be nonempty with matching feature dimensions")
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("parent feature arrays must be finite")

    ns, nt = source.shape[0], target.shape[0]
    for name, indices, parent_size in (
        ("source", source_selected_indices, ns),
        ("target", target_selected_indices, nt),
    ):
        index_array = np.asarray(indices)
        if index_array.ndim != 1 or index_array.size < 1 or not np.issubdtype(index_array.dtype, np.integer):
            raise ValueError(f"{name} selected indices must be a nonempty integer vector")
        if np.any(index_array < 0) or np.any(index_array >= parent_size):
            raise ValueError(f"{name} selected index is outside the parent population")
        if np.unique(index_array).size != index_array.size:
            raise ValueError(f"{name} selected indices must be distinct")
    gram_bytes = 8 * (ns * ns + nt * nt + ns * nt)
    if max_gram_storage_bytes is not None:
        try:
            storage_limit = int(max_gram_storage_bytes)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("max_gram_storage_bytes must be an integer or None") from None
        if storage_limit < 1 or storage_limit != max_gram_storage_bytes:
            raise ValueError("max_gram_storage_bytes must be a positive integer or None")
        if gram_bytes > storage_limit:
            raise MemoryError(
                f"full-parent RBF Gram storage requires {gram_bytes} bytes, "
                f"exceeding limit {storage_limit}"
            )

    source_gram = rbf_gram(source, bandwidth=bandwidth)
    target_gram = rbf_gram(target, bandwidth=bandwidth)
    cross_gram = rbf_gram(source, target, bandwidth=bandwidth)
    result = finite_population_martingale_population_mmd(
        source_gram,
        target_gram,
        cross_gram,
        source_selected_indices,
        target_selected_indices,
        alpha_mmd,
        bound=bound,
        smoothness=smoothness,
        c1=c1,
        c2=c2,
        outer_method=outer_method,
    )
    result["full_parent_empirical_mmd_alternative"] = (
        full_parent_hilbert_eb_population_mmd_from_grams(
            source_gram,
            target_gram,
            cross_gram,
            alpha_mmd,
            bound=bound,
            smoothness=smoothness,
            c1=c1,
            c2=c2,
        )
    )
    result["kernel"] = "normalized_rbf"
    result["bandwidth"] = float(bandwidth)
    result["parent_sizes"] = {"source": ns, "target": nt}
    result["gram_storage_bytes"] = int(gram_bytes)
    result["gram_storage_mib"] = float(gram_bytes / (1024.0 ** 2))
    result["max_gram_storage_bytes"] = max_gram_storage_bytes
    # For normalized RBF, k(x,y) is nonnegative and k(x,x)=1, so
    # MMD(P,Q)^2 <= E k(X,X') + E k(Y,Y') <= 2.
    result["kernel_mmd_diameter_upper"] = math.sqrt(2.0)
    result["finite_parent_mmd_upper_capped"] = min(
        float(result["finite_parent_mmd_upper"]), math.sqrt(2.0)
    )
    result["population_mmd_upper_capped"] = min(
        float(result["population_mmd_upper"]), math.sqrt(2.0)
    )
    return result
