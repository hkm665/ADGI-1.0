"""Experimental canonical basis for repeated singular/eigenvalue subspaces.

This module is diagnostic only. It does not replace the frozen CT-EXP-018 sampler.
"""
from __future__ import annotations

import numpy as np


def canonical_basis_from_projector(
    projector: np.ndarray,
    rank: int,
    *,
    tolerance: float = 1e-12,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Construct a deterministic coordinate-pivot basis from a subspace projector.

    The projector, unlike an individual orthonormal basis, is invariant to rotations
    within an exactly repeated-eigenvalue subspace. Coordinate axes are considered
    in ascending order; twice-reorthogonalized projected axes form the basis.
    """
    p = np.asarray(projector, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] == 0:
        raise ValueError("projector must be a nonempty square matrix")
    if not np.all(np.isfinite(p)):
        raise ValueError("projector must contain only finite values")
    if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= p.shape[0]:
        raise ValueError("rank must be an integer in [1, dimension]")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if not np.allclose(p, p.T, rtol=0.0, atol=100 * tolerance):
        raise ValueError("projector must be symmetric")

    p = 0.5 * (p + p.T)
    if not np.allclose(p @ p, p, rtol=0.0, atol=100 * tolerance):
        raise ValueError("matrix must be an approximately idempotent projector")
    if not np.isclose(float(np.trace(p)), rank, rtol=0.0, atol=100 * tolerance):
        raise ValueError("projector trace must agree with requested rank")
    basis: list[np.ndarray] = []
    pivot_trace: list[dict] = []
    selected_pivots: list[dict] = []
    for axis in range(p.shape[0]):
        vector = p[:, axis].copy()
        projected_column_norm = float(np.linalg.norm(vector))
        # Two-pass modified Gram-Schmidt limits loss of orthogonality.
        for _ in range(2):
            for previous in basis:
                vector -= previous * float(previous @ vector)
        norm = float(np.linalg.norm(vector))
        selected = norm > tolerance
        relative_residual = (
            norm / projected_column_norm if projected_column_norm > 0.0 else 0.0
        )
        pivot = {
            "axis": axis,
            "projected_column_norm": projected_column_norm,
            "residual_norm_after_reorthogonalization": norm,
            "relative_residual": relative_residual,
            "threshold_margin": norm / tolerance,
            "selected": selected,
        }
        pivot_trace.append(pivot)
        if not selected:
            continue
        vector /= norm
        # The selected coordinate is the pivot. Use it for orientation rather
        # than scanning earlier coordinates that may be near the tolerance.
        if vector[axis] < 0.0:
            vector = -vector
        basis.append(vector)
        selected_pivots.append(pivot)
        if len(basis) == rank:
            break

    if len(basis) != rank:
        raise ValueError("projector does not yield the requested numerical rank")
    result = np.column_stack(basis)
    if not np.allclose(result.T @ result, np.eye(rank), rtol=0.0, atol=1e-10):
        raise ArithmeticError("canonical basis failed orthonormality check")
    diagnostics = {
        "pivot_tolerance": float(tolerance),
        "selected_axes": [item["axis"] for item in selected_pivots],
        "selected_pivot_residual_norms": [
            item["residual_norm_after_reorthogonalization"]
            for item in selected_pivots
        ],
        "minimum_selected_pivot_residual_norm": min(
            item["residual_norm_after_reorthogonalization"]
            for item in selected_pivots
        ),
        "minimum_selected_threshold_margin": min(
            item["threshold_margin"] for item in selected_pivots
        ),
        "minimum_selected_relative_residual": min(
            item["relative_residual"] for item in selected_pivots
        ),
        "pivot_trace": pivot_trace,
    }
    return (result, diagnostics) if return_diagnostics else result


def canonical_factor_from_svd(
    matrix: np.ndarray,
    *,
    cluster_relative_tolerance: float = 1e-12,
    pivot_tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Build a diagnostic factor using canonical bases for clustered SVD subspaces.

    Singular values are clustered using a local relative gap, invariant to a
    common positive rescaling of the matrix. A cluster is represented by its
    mean singular value; callers must inspect cluster spreads and reconstruction
    error before interpreting the factor.
    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError("matrix must be a nonempty square matrix")
    if not np.all(np.isfinite(a)):
        raise ValueError("matrix must contain only finite values")
    if not np.allclose(a, a.T, rtol=0.0, atol=1e-12):
        raise ValueError("matrix must be symmetric")
    if float(np.min(np.linalg.eigvalsh(0.5 * (a + a.T)))) <= 0.0:
        raise ValueError("matrix must be positive definite")
    if not np.isfinite(cluster_relative_tolerance) or cluster_relative_tolerance < 0:
        raise ValueError("cluster tolerance must be finite and nonnegative")

    u, singular_values, _ = np.linalg.svd(a)
    groups: list[tuple[int, int]] = []
    start = 0
    for stop in range(1, len(singular_values) + 1):
        if stop == len(singular_values) or (
            abs(float(singular_values[stop] - singular_values[start]))
            > cluster_relative_tolerance * max(
                abs(float(singular_values[start])), np.finfo(np.float64).tiny
            )
        ):
            groups.append((start, stop))
            start = stop

    canonical_columns = []
    factor_values = []
    cluster_metadata = []
    for start, stop in groups:
        subspace = u[:, start:stop]
        projector = subspace @ subspace.T
        basis, pivot_diagnostics = canonical_basis_from_projector(
            projector,
            stop - start,
            tolerance=pivot_tolerance,
            return_diagnostics=True,
        )
        representative = float(np.mean(singular_values[start:stop]))
        canonical_columns.append(basis)
        factor_values.extend([representative] * (stop - start))
        cluster_metadata.append({
            "start": start,
            "stop": stop,
            "rank": stop - start,
            "singular_value_min": float(np.min(singular_values[start:stop])),
            "singular_value_max": float(np.max(singular_values[start:stop])),
            "singular_value_spread": float(np.ptp(singular_values[start:stop])),
            "representative_singular_value": representative,
            "pivot_diagnostics": pivot_diagnostics,
        })

    canonical_vectors = np.column_stack(canonical_columns)
    factor = canonical_vectors * np.sqrt(np.asarray(factor_values))[None, :]
    return factor, canonical_vectors, cluster_metadata
