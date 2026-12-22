"""Research-only spectral resolution tri-state diagnostic.

This module never changes the production canonical SVD helper or CT sampler.
It distinguishes adjacent eigenvalue gaps from isolated invariant subspaces;
an unresolved internal gap is not a claim of exact eigenvalue multiplicity.
"""
from __future__ import annotations

import numpy as np


def classify_symmetric_spectrum(
    matrix: np.ndarray,
    *,
    relative_tolerance: float = 1e-12,
    guard_multiplier: float = 0.5,
) -> dict:
    """Classify spectral gaps and isolated subspaces using a heuristic guard.

    A pair is RESOLVED_SEPARATED only when its observed gap exceeds the sum
    of the local relative tolerance, both computed eigenpair residuals, and
    the dimension-scaled roundoff sensitivity guard. Otherwise the pair is
    UNRESOLVED_GAP.

    Contiguous unresolved gaps form blocks. A block with at least two
    eigenvalues and at least one resolved external boundary is reported as
    ISOLATED_SUBSPACE_CLUSTER. This identifies a separated invariant
    subspace, not exact equality or algebraic multiplicity of its eigenvalues.
    A block spanning the whole spectrum is UNRESOLVED_SPECTRUM.
    """
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.shape[0] < 2:
        raise ValueError("matrix must be square with dimension at least two")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix must contain only finite values")
    if not np.allclose(values, values.T, rtol=1e-12, atol=1e-14):
        raise ValueError("matrix must be symmetric")
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0.0:
        raise ValueError("relative_tolerance must be finite and positive")
    if not np.isfinite(guard_multiplier) or guard_multiplier < 0.0:
        raise ValueError("guard_multiplier must be finite and nonnegative")

    symmetric = 0.5 * (values + values.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    residual_vectors = symmetric @ eigenvectors - eigenvectors * eigenvalues[None, :]
    residuals = np.linalg.norm(residual_vectors, axis=0)
    spectral_norm = float(np.linalg.norm(symmetric, ord=2))
    n = symmetric.shape[0]
    eps = np.finfo(np.float64).eps
    gamma_n = (n * eps) / (1.0 - n * eps)

    pair_records = []
    separated = []
    for index in range(n - 1):
        gap = float(eigenvalues[index + 1] - eigenvalues[index])
        local_relative = relative_tolerance * max(
            abs(float(eigenvalues[index])),
            abs(float(eigenvalues[index + 1])),
            np.finfo(np.float64).tiny,
        )
        residual_radius = float(residuals[index] + residuals[index + 1])
        roundoff_guard = float(guard_multiplier * gamma_n * spectral_norm)
        threshold = float(local_relative + residual_radius + roundoff_guard)
        is_separated = bool(gap > threshold)
        separated.append(is_separated)
        pair_records.append({
            "lower_index": index,
            "upper_index": index + 1,
            "observed_gap": gap,
            "local_relative_term": float(local_relative),
            "residual_radius": residual_radius,
            "roundoff_guard": roundoff_guard,
            "threshold": threshold,
            "margin": float(gap - threshold),
            "status": "RESOLVED_SEPARATED" if is_separated else "UNRESOLVED_GAP",
        })

    blocks = []
    start = 0
    for index, is_separated in enumerate(separated):
        if is_separated:
            stop = index + 1
            blocks.append((start, stop))
            start = stop
    blocks.append((start, n))

    block_records = []
    for start, stop in blocks:
        rank = stop - start
        if rank == 1:
            status = "RESOLVED_SINGLETON"
        elif start == 0 and stop == n:
            status = "UNRESOLVED_SPECTRUM"
        else:
            status = "ISOLATED_SUBSPACE_CLUSTER"
        block_records.append({
            "start": start,
            "stop": stop,
            "rank": rank,
            "status": status,
            "eigenvalue_min": float(eigenvalues[start]),
            "eigenvalue_max": float(eigenvalues[stop - 1]),
            "internal_gaps_unresolved": bool(rank > 1),
            "external_left_gap_resolved": bool(start > 0),
            "external_right_gap_resolved": bool(stop < n),
        })

    return {
        "dimension": n,
        "eigenvalues": eigenvalues.tolist(),
        "eigenpair_residuals": residuals.tolist(),
        "spectral_norm": spectral_norm,
        "gamma_n": float(gamma_n),
        "relative_tolerance": float(relative_tolerance),
        "guard_multiplier": float(guard_multiplier),
        "pair_records": pair_records,
        "blocks": block_records,
        "interpretation": (
            "Heuristic numerical-resolution diagnostic only. ISOLATED_SUBSPACE_CLUSTER "
            "means the subspace is separated from its complement; it does not assert "
            "that the eigenvalues inside the block are exactly equal."
        ),
    }


def run_dimension_sweep(
    *,
    dimensions: tuple[int, ...] = (4, 8, 16, 32, 64),
    scales: tuple[float, ...] = (1e-8, 1.0, 1e8),
    seed: int = 20261222,
) -> dict:
    """Exercise exact-cluster and resolved-separation controls across dimensions."""
    records = []
    for dimension in dimensions:
        if dimension < 4:
            raise ValueError("dimension sweep requires dimensions >= 4")
        spectrum = np.geomspace(1.0, 1e-4, dimension)
        pair_index = dimension // 2 - 1
        pair_value = float(np.sqrt(spectrum[pair_index] * spectrum[pair_index + 1]))
        spectrum[pair_index:pair_index + 2] = pair_value
        rng = np.random.default_rng(seed + dimension)
        raw = rng.normal(size=(dimension, dimension))
        q, r = np.linalg.qr(raw)
        q = q * np.where(np.diag(r) < 0.0, -1.0, 1.0)[None, :]
        for scale in scales:
            for geometry in ("diagonal", "rotated"):
                base = np.diag(scale * spectrum)
                matrix = base if geometry == "diagonal" else q @ base @ q.T
                matrix = 0.5 * (matrix + matrix.T)
                exact_cluster = classify_symmetric_spectrum(matrix)
                block = next(
                    item for item in exact_cluster["blocks"]
                    if item["start"] <= pair_index and item["stop"] >= pair_index + 2
                )
                records.append({
                    "dimension": dimension,
                    "scale": float(scale),
                    "geometry": geometry,
                    "control": "equal_pair",
                    "status": block["status"],
                    "block_rank": block["rank"],
                    "pair_gap_status": exact_cluster["pair_records"][pair_index]["status"],
                    "minimum_eigenvalue": float(min(exact_cluster["eigenvalues"])),
                })

                separated_spectrum = scale * spectrum.copy()
                separated_spectrum[pair_index + 1] = (
                    separated_spectrum[pair_index] * (1.0 - 1e-8)
                )
                separated_base = np.diag(separated_spectrum)
                separated_matrix = (
                    separated_base if geometry == "diagonal"
                    else q @ separated_base @ q.T
                )
                separated_matrix = 0.5 * (separated_matrix + separated_matrix.T)
                separated_result = classify_symmetric_spectrum(separated_matrix)
                pair_status = separated_result["pair_records"][pair_index]["status"]
                records.append({
                    "dimension": dimension,
                    "scale": float(scale),
                    "geometry": geometry,
                    "control": "separated_pair",
                    "status": pair_status,
                    "block_rank": None,
                    "pair_gap_status": pair_status,
                    "minimum_eigenvalue": float(min(separated_result["eigenvalues"])),
                })
    return {
        "status": "NON_FORMAL_SPECTRAL_RESOLUTION_DIMENSION_SWEEP",
        "dimensions": list(dimensions),
        "scales": list(scales),
        "record_count": len(records),
        "records": records,
        "decision_boundary": (
            "An unresolved internal gap is not exact multiplicity. A bounded block "
            "with unresolved internal gaps and resolved external separation is an "
            "isolated invariant subspace; no exact repeated-eigenvalue claim is made."
        ),
    }


def run_gap_boundary_sweep(
    *,
    dimensions: tuple[int, ...] = (4, 8, 16, 32, 64),
    scales: tuple[float, ...] = (1e-8, 1.0, 1e8),
    geometries: tuple[str, ...] = ("diagonal", "rotated"),
    target_gap_threshold_ratios: tuple[float, ...] = (
        0.80, 0.85, 0.90, 0.95, 0.975, 1.0, 1.025, 1.05, 1.10, 1.15, 1.20,
    ),
    perturbation_threshold_multipliers: tuple[float, ...] = (
        0.0, 0.25, 0.5, 1.0, 2.0,
    ),
    seed: int = 20261222,
) -> dict:
    """Sweep the decision boundary and symmetric perturbation sensitivity.

    Perturbation magnitudes are expressed relative to the *unperturbed
    candidate threshold*, not as a probability or a certified backward error.
    The returned projector distance is an empirical stability diagnostic.
    """
    records = []
    relative_tolerance = 1e-12
    guard_multiplier = 0.5
    for dimension in dimensions:
        if dimension < 4:
            raise ValueError("dimensions must be >= 4")
        spectrum = np.geomspace(0.25, 4.0, dimension)
        pair_index = dimension // 2 - 1
        center = float(np.sqrt(spectrum[pair_index] * spectrum[pair_index + 1]))
        rng = np.random.default_rng(seed + 1009 * dimension)
        raw = rng.normal(size=(dimension, dimension))
        q, r = np.linalg.qr(raw)
        q = q * np.where(np.diag(r) < 0.0, -1.0, 1.0)[None, :]
        perturbation_raw = rng.normal(size=(dimension, dimension))
        perturbation = 0.5 * (perturbation_raw + perturbation_raw.T)
        perturbation_norm = float(np.linalg.norm(perturbation, ord=2))
        if perturbation_norm == 0.0:
            raise RuntimeError("degenerate deterministic perturbation")
        perturbation = perturbation / perturbation_norm

        for scale in scales:
            base_norm = float(4.0 * scale)
            gamma_n = (dimension * np.finfo(np.float64).eps) / (
                1.0 - dimension * np.finfo(np.float64).eps
            )
            for geometry in geometries:
                if geometry not in ("diagonal", "rotated"):
                    raise ValueError("geometry must be diagonal or rotated")
                for target_ratio in target_gap_threshold_ratios:
                    if not np.isfinite(target_ratio) or target_ratio <= 0.0:
                        raise ValueError("target ratios must be finite and positive")
                    threshold_design = (
                        relative_tolerance * center * scale
                        + guard_multiplier * gamma_n * base_norm
                    )
                    target_gap = float(target_ratio * threshold_design)
                    eigenvalues = scale * spectrum.copy()
                    eigenvalues[pair_index] = scale * center - target_gap / 2.0
                    eigenvalues[pair_index + 1] = scale * center + target_gap / 2.0
                    base = np.diag(eigenvalues)
                    baseline_matrix = base if geometry == "diagonal" else q @ base @ q.T
                    baseline_matrix = 0.5 * (baseline_matrix + baseline_matrix.T)
                    baseline = classify_symmetric_spectrum(
                        baseline_matrix,
                        relative_tolerance=relative_tolerance,
                        guard_multiplier=guard_multiplier,
                    )
                    baseline_vectors = np.linalg.eigh(baseline_matrix)[1][:, pair_index:pair_index + 2]
                    baseline_projector = baseline_vectors @ baseline_vectors.T
                    baseline_pair = baseline["pair_records"][pair_index]
                    for perturbation_multiplier in perturbation_threshold_multipliers:
                        if not np.isfinite(perturbation_multiplier) or perturbation_multiplier < 0.0:
                            raise ValueError("perturbation multipliers must be finite and nonnegative")
                        delta = (
                            perturbation_multiplier
                            * baseline_pair["threshold"]
                            * perturbation
                        )
                        matrix = baseline_matrix + delta
                        matrix = 0.5 * (matrix + matrix.T)
                        result = classify_symmetric_spectrum(
                            matrix,
                            relative_tolerance=relative_tolerance,
                            guard_multiplier=guard_multiplier,
                        )
                        vectors = np.linalg.eigh(matrix)[1][:, pair_index:pair_index + 2]
                        projector = vectors @ vectors.T
                        projector_distance = float(
                            np.linalg.norm(projector - baseline_projector, ord=2)
                        )
                        pair = result["pair_records"][pair_index]
                        ratio = (
                            float(pair["observed_gap"] / pair["threshold"])
                            if pair["threshold"] > 0.0 else float("inf")
                        )
                        records.append({
                            "dimension": dimension,
                            "scale": float(scale),
                            "geometry": geometry,
                            "target_gap_threshold_ratio": float(target_ratio),
                            "actual_gap_threshold_ratio": ratio,
                            "perturbation_threshold_multiplier": float(perturbation_multiplier),
                            "perturbation_spectral_norm": float(np.linalg.norm(delta, ord=2)),
                            "observed_gap": pair["observed_gap"],
                            "candidate_threshold": pair["threshold"],
                            "decision_margin": pair["margin"],
                            "pair_status": pair["status"],
                            "projector_distance_from_unperturbed": projector_distance,
                            "minimum_eigenvalue": float(min(result["eigenvalues"])),
                            "accepted_as_spd": bool(min(result["eigenvalues"]) > 0.0),
                            "eigenpair_residual_sum": pair["residual_radius"],
                        })
    return {
        "status": "NON_FORMAL_SPECTRAL_GAP_BOUNDARY_AND_PERTURBATION_SWEEP",
        "record_count": len(records),
        "dimensions": list(dimensions),
        "scales": list(scales),
        "geometries": list(geometries),
        "target_gap_threshold_ratios": list(target_gap_threshold_ratios),
        "perturbation_threshold_multipliers": list(perturbation_threshold_multipliers),
        "relative_tolerance": relative_tolerance,
        "guard_multiplier": guard_multiplier,
        "records": records,
        "interpretation": (
            "Finite synthetic sensitivity diagnostic. Perturbation sizes are relative "
            "to the computed baseline threshold; projector distances are empirical. "
            "No universal backward-error or coverage guarantee is implied."
        ),
    }
