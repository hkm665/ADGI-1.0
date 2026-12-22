"""Research-only spectral resolution tri-state diagnostic.

This module never changes the production canonical SVD helper or CT sampler.
It distinguishes adjacent eigenvalue gaps from isolated invariant subspaces;
an unresolved internal gap is not a claim of exact eigenvalue multiplicity.
"""
from __future__ import annotations

import math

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



def run_subspace_coupling_sweep(
    *,
    dimensions: tuple[int, ...] = (4, 8, 16, 32),
    scales: tuple[float, ...] = (1e-8, 1.0, 1e8),
    geometries: tuple[str, ...] = ("diagonal", "rotated"),
    external_gap_over_perturbation: tuple[float, ...] = (100.0, 10.0, 2.0, 1.0),
    random_directions: int = 8,
    internal_gap_fractions: tuple[float, ...] = (0.01, 0.1, 0.25),
    seed: int = 20261223,
) -> dict:
    """Probe invariant-subspace stability with external and internal controls.

    Random perturbations are scaled to the minimum actual external gap.
    Adversarial directions couple either target eigenvector to the nearest
    left/right external eigenvector and are scaled to that side's actual gap.
    Internal-only controls act entirely inside the target 2D eigenspace and
    are scaled below its minimum external gap; they may split the pair but
    should not move the full target subspace.
    """
    if random_directions < 1:
        raise ValueError("random_directions must be positive")
    if any(d < 4 for d in dimensions):
        raise ValueError("dimensions must be >= 4")
    if any((not np.isfinite(s) or s <= 0.0) for s in scales):
        raise ValueError("scales must be finite and positive")
    if any((not np.isfinite(r) or r < 1.0) for r in external_gap_over_perturbation):
        raise ValueError("external gap / perturbation ratios must be finite and >= 1")
    if any((not np.isfinite(f) or f <= 0.0 or f >= 1.0) for f in internal_gap_fractions):
        raise ValueError("internal gap fractions must be finite and between zero and one")
    if any(g not in ("diagonal", "rotated") for g in geometries):
        raise ValueError("geometry must be diagonal or rotated")

    records = []
    for dimension in dimensions:
        pair_index = dimension // 2 - 1
        lower_count = pair_index
        upper_count = dimension - pair_index - 2
        lower = np.linspace(0.5, 0.9, lower_count).tolist()
        upper = np.linspace(1.1, 1.5, upper_count).tolist()
        spectrum = np.asarray(lower + [1.0, 1.0] + upper, dtype=np.float64)
        if spectrum.size != dimension or not np.all(np.diff(spectrum) >= 0.0):
            raise RuntimeError("failed to construct ordered target spectrum")
        raw = np.random.default_rng(seed + 7919 * dimension).normal(
            size=(dimension, dimension)
        )
        q, qr = np.linalg.qr(raw)
        q = q * np.where(np.diag(qr) < 0.0, -1.0, 1.0)[None, :]
        for scale in scales:
            for geometry in geometries:
                basis = np.eye(dimension) if geometry == "diagonal" else q
                baseline_matrix = basis @ np.diag(scale * spectrum) @ basis.T
                baseline_matrix = 0.5 * (baseline_matrix + baseline_matrix.T)
                base_values, base_vectors = np.linalg.eigh(baseline_matrix)
                base_subspace = base_vectors[:, pair_index:pair_index + 2]
                base_projector = base_subspace @ base_subspace.T
                left_gap = float(base_values[pair_index] - base_values[pair_index - 1])
                right_gap = float(base_values[pair_index + 2] - base_values[pair_index + 1])
                min_external_gap = min(left_gap, right_gap)

                for ratio in external_gap_over_perturbation:
                    random_norm = min_external_gap / ratio
                    for direction_index in range(random_directions):
                        rng = np.random.default_rng(
                            seed + dimension * 1000003
                            + int(round(math.log10(scale) * 1000)) * 1009
                            + direction_index + int(round(ratio * 100))
                        )
                        raw_direction = rng.normal(size=(dimension, dimension))
                        direction = 0.5 * (raw_direction + raw_direction.T)
                        direction /= float(np.linalg.norm(direction, ord=2))
                        delta = basis @ (random_norm * direction) @ basis.T
                        matrix = 0.5 * (baseline_matrix + delta + (baseline_matrix + delta).T)
                        records.append(_subspace_perturbation_record(
                            matrix, baseline_matrix, base_subspace, base_projector, pair_index,
                            dimension, scale, geometry, ratio, "random_" + str(direction_index),
                            min_external_gap, random_norm, left_gap, right_gap,
                        ))

                    for side, external_index, side_gap in (
                        ("left", pair_index - 1, left_gap),
                        ("right", pair_index + 2, right_gap),
                    ):
                        for target_offset in (0, 1):
                            target_index = pair_index + target_offset
                            coupling = np.zeros((dimension, dimension), dtype=np.float64)
                            coupling[target_index, external_index] = 1.0
                            coupling[external_index, target_index] = 1.0
                            delta = basis @ ((side_gap / ratio) * coupling) @ basis.T
                            matrix = 0.5 * (baseline_matrix + delta + (baseline_matrix + delta).T)
                            records.append(_subspace_perturbation_record(
                                matrix, baseline_matrix, base_subspace, base_projector, pair_index,
                                dimension, scale, geometry, ratio,
                                f"adversarial_{side}_target{target_offset}",
                                side_gap, side_gap / ratio, left_gap, right_gap,
                            ))

                for fraction in internal_gap_fractions:
                    internal_directions = (
                        ("internal_diagonal", np.asarray([[1.0, 0.0], [0.0, -1.0]])),
                        ("internal_offdiagonal", np.asarray([[0.0, 1.0], [1.0, 0.0]])),
                    )
                    for direction_name, block in internal_directions:
                        direction = np.zeros((dimension, dimension), dtype=np.float64)
                        direction[pair_index:pair_index + 2, pair_index:pair_index + 2] = block
                        norm = min_external_gap * fraction
                        delta = basis @ (norm * direction) @ basis.T
                        matrix = 0.5 * (baseline_matrix + delta + (baseline_matrix + delta).T)
                        records.append(_subspace_perturbation_record(
                            matrix, baseline_matrix, base_subspace, base_projector, pair_index,
                            dimension, scale, geometry, None,
                            f"{direction_name}_{fraction:g}",
                            min_external_gap, norm, left_gap, right_gap,
                        ))

    return {
        "status": "NON_FORMAL_SUBSPACE_RANDOM_ADVERSARIAL_AND_INTERNAL_CONTROL_SWEEP",
        "record_count": len(records),
        "dimensions": list(dimensions),
        "scales": list(scales),
        "geometries": list(geometries),
        "external_gap_over_perturbation": list(external_gap_over_perturbation),
        "random_directions_per_case": random_directions,
        "internal_gap_fractions": list(internal_gap_fractions),
        "records": records,
        "interpretation": (
            "Finite synthetic sensitivity experiment. Random perturbations use the "
            "minimum actual external gap; each adversarial coupling uses its own side "
            "gap. Internal-only controls split the pair without coupling to the "
            "complement. Principal angles and projector distances are empirical; no "
            "universal perturbation theorem or probability guarantee is asserted."
        ),
    }


def _subspace_perturbation_record(
    matrix: np.ndarray,
    baseline_matrix: np.ndarray,
    baseline_subspace: np.ndarray,
    baseline_projector: np.ndarray,
    pair_index: int,
    dimension: int,
    scale: float,
    geometry: str,
    gap_ratio: float | None,
    direction_name: str,
    reference_gap: float,
    requested_perturbation_norm: float,
    left_gap: float,
    right_gap: float,
) -> dict:
    values, vectors = np.linalg.eigh(matrix)

    # Keep the original fixed-rank slice as an explicit diagnostic. When an
    # eigenvalue crosses either external boundary, this slice can exchange
    # eigenvectors even if the continuously tracked two-dimensional subspace
    # remains close to its baseline orientation.
    fixed_indices = (pair_index, pair_index + 1)
    fixed_subspace = vectors[:, fixed_indices]
    fixed_singular = np.linalg.svd(
        baseline_subspace.T @ fixed_subspace, compute_uv=False
    )
    fixed_singular = np.clip(fixed_singular, 0.0, 1.0)
    fixed_angles = np.arccos(fixed_singular)
    fixed_projector = fixed_subspace @ fixed_subspace.T
    fixed_left_gap = float(values[pair_index] - values[pair_index - 1])
    fixed_right_gap = float(values[pair_index + 2] - values[pair_index + 1])

    # Independently identify the rank-2 eigenspace with maximum total squared
    # overlap with the baseline subspace. This is a tracking diagnostic, not
    # a claim that the selected eigenvalues remain a contiguous spectral block.
    candidate_matches = []
    for first in range(dimension - 1):
        for second in range(first + 1, dimension):
            candidate = vectors[:, (first, second)]
            candidate_singular = np.linalg.svd(
                baseline_subspace.T @ candidate, compute_uv=False
            )
            candidate_singular = np.clip(candidate_singular, 0.0, 1.0)
            score = float(np.sum(candidate_singular ** 2))
            candidate_matches.append((score, (first, second), candidate_singular))
    candidate_matches.sort(key=lambda item: (-item[0], item[1]))
    matched_score, matched_indices, matched_singular = candidate_matches[0]
    second_best_score = (
        candidate_matches[1][0] if len(candidate_matches) > 1 else -1.0
    )
    overlap_score_margin = float(matched_score - second_best_score)
    overlap_match_ambiguous = bool(overlap_score_margin <= 1e-10)
    matched_subspace = vectors[:, matched_indices]
    matched_angles = np.arccos(matched_singular)
    matched_projector = matched_subspace @ matched_subspace.T
    excluded = [i for i in range(dimension) if i not in matched_indices]
    matched_separation = min(
        abs(float(values[i] - values[j]))
        for i in matched_indices for j in excluded
    )
    eigenpair_residuals = np.linalg.norm(
        matrix @ vectors - vectors * values[None, :], axis=0
    )
    matched_boundary_residual = max(
        float(eigenpair_residuals[i] + eigenpair_residuals[j])
        for i in matched_indices for j in excluded
    )
    eps = np.finfo(np.float64).eps
    gamma_n = dimension * eps / (1.0 - dimension * eps)
    spectral_norm = float(np.linalg.norm(matrix, ord=2))
    spectral_resolution_floor = (
        matched_boundary_residual + gamma_n * spectral_norm
    )
    separation_unresolved = bool(
        matched_separation <= spectral_resolution_floor
    )

    # Grow the smallest contiguous spectral interval containing the
    # overlap-matched indices until each available external boundary is
    # numerically resolved. This is a conservative cluster diagnostic:
    # it may enlarge rank when repeated/near-repeated external eigenvalues
    # touch the matched block. It does not infer a latent "true" dimension.
    # Partition the full sorted spectrum at each numerically resolved adjacent
    # gap. Matched indices can belong to more than one component; do not force
    # their minimum/maximum envelope to masquerade as one connected cluster.
    boundary_records = []
    for boundary in range(dimension - 1):
        gap = float(values[boundary + 1] - values[boundary])
        local_floor = float(
            eigenpair_residuals[boundary]
            + eigenpair_residuals[boundary + 1]
            + gamma_n * spectral_norm
        )
        boundary_records.append({
            "left_index": boundary,
            "right_index": boundary + 1,
            "gap": gap,
            "resolution_floor": local_floor,
            "resolved": bool(gap > local_floor),
        })

    all_spectral_components = []
    component_left = 0
    for boundary_record in boundary_records:
        if boundary_record["resolved"]:
            component_right = boundary_record["left_index"]
            all_spectral_components.append(
                list(range(component_left, component_right + 1))
            )
            component_left = component_right + 1
    all_spectral_components.append(list(range(component_left, dimension)))

    matched_set = set(matched_indices)
    selected_components = [
        indices for indices in all_spectral_components
        if matched_set.intersection(indices)
    ]
    spectral_cluster_components = []
    for indices in selected_components:
        left_index, right_index = indices[0], indices[-1]
        left_record = (
            boundary_records[left_index - 1] if left_index > 0 else None
        )
        right_record = (
            boundary_records[right_index] if right_index < dimension - 1 else None
        )
        spectral_cluster_components.append({
            "indices": indices,
            "rank": len(indices),
            "left_boundary_gap": (
                None if left_record is None else left_record["gap"]
            ),
            "left_boundary_resolution_floor": (
                None if left_record is None else left_record["resolution_floor"]
            ),
            "right_boundary_gap": (
                None if right_record is None else right_record["gap"]
            ),
            "right_boundary_resolution_floor": (
                None if right_record is None else right_record["resolution_floor"]
            ),
            "status": (
                "UNRESOLVED_FULL_SPECTRUM"
                if len(indices) == dimension
                else "ISOLATED_SPECTRAL_CLUSTER"
            ),
        })

    spectral_cluster_indices = sorted(
        index
        for component in spectral_cluster_components
        for index in component["indices"]
    )
    spectral_cluster_rank = len(spectral_cluster_indices)
    spectral_cluster_component_count = len(spectral_cluster_components)
    spectral_cluster_envelope_indices = list(
        range(min(spectral_cluster_indices), max(spectral_cluster_indices) + 1)
    )
    spectral_cluster_left = min(spectral_cluster_indices)
    spectral_cluster_right = max(spectral_cluster_indices)
    spectral_cluster_left_gap = (
        float(values[spectral_cluster_left] - values[spectral_cluster_left - 1])
        if spectral_cluster_left > 0 else None
    )
    spectral_cluster_right_gap = (
        float(values[spectral_cluster_right + 1] - values[spectral_cluster_right])
        if spectral_cluster_right < dimension - 1 else None
    )
    left_boundary_resolution_floor = (
        None if spectral_cluster_left == 0
        else boundary_records[spectral_cluster_left - 1]["resolution_floor"]
    )
    right_boundary_resolution_floor = (
        None if spectral_cluster_right == dimension - 1
        else boundary_records[spectral_cluster_right]["resolution_floor"]
    )
    cluster_spans_full_spectrum = (
        spectral_cluster_component_count == 1
        and spectral_cluster_rank == dimension
    )
    if cluster_spans_full_spectrum:
        spectral_cluster_status = "UNRESOLVED_FULL_SPECTRUM"
    elif spectral_cluster_component_count > 1:
        spectral_cluster_status = "MULTIPLE_ISOLATED_SPECTRAL_CLUSTERS"
    else:
        spectral_cluster_status = "ISOLATED_SPECTRAL_CLUSTER"

    overlap_match_ambiguous = bool(
        overlap_match_ambiguous or separation_unresolved
    )
    ambiguity_reasons = []
    if overlap_score_margin <= 1e-10:
        ambiguity_reasons.append("OVERLAP_SCORE_TIE")
    if separation_unresolved:
        ambiguity_reasons.append("EXTERNAL_SEPARATION_BELOW_NUMERICAL_FLOOR")
    if spectral_cluster_rank > len(matched_indices):
        ambiguity_reasons.append("ADAPTIVE_CLUSTER_EXPANSION_REQUIRED")
    if cluster_spans_full_spectrum:
        ambiguity_reasons.append("NO_RESOLVED_SPECTRAL_BOUNDARY")

    return {
        "dimension": dimension,
        "scale": float(scale),
        "geometry": geometry,
        "external_gap_over_perturbation": (
            None if gap_ratio is None else float(gap_ratio)
        ),
        "direction": direction_name,
        "reference_external_gap": float(reference_gap),
        "requested_perturbation_norm": float(requested_perturbation_norm),
        "actual_perturbation_norm": float(np.linalg.norm(matrix - baseline_matrix, ord=2)),
        # Backward-compatible fields below are the fixed sorted-rank slice.
        "principal_angle_max_radians": float(max(fixed_angles)),
        "principal_angle_min_radians": float(min(fixed_angles)),
        "minimum_singular_value_overlap": float(min(fixed_singular)),
        "projector_operator_distance": float(np.linalg.norm(fixed_projector - baseline_projector, ord=2)),
        "projector_frobenius_distance": float(np.linalg.norm(fixed_projector - baseline_projector, ord="fro")),
        "fixed_rank_indices": list(fixed_indices),
        "fixed_rank_eigenvalue_min": float(values[pair_index]),
        "fixed_rank_eigenvalue_max": float(values[pair_index + 1]),
        "fixed_rank_external_gap_left": fixed_left_gap,
        "fixed_rank_external_gap_right": fixed_right_gap,
        "overlap_matched_indices": list(matched_indices),
        "overlap_matched_score": matched_score,
        "overlap_matched_second_best_score": float(second_best_score),
        "overlap_matched_score_margin": overlap_score_margin,
        "overlap_match_status": (
            "AMBIGUOUS_OVERLAP_MATCH" if overlap_match_ambiguous
            else "UNIQUE_OVERLAP_MATCH"
        ),
        "overlap_match_ambiguity_reasons": ambiguity_reasons,
        "matched_boundary_residual": float(matched_boundary_residual),
        "spectral_resolution_floor": float(spectral_resolution_floor),
        "matched_separation_resolved": not separation_unresolved,
        "spectral_cluster_indices": spectral_cluster_indices,
        # Sum of ranks across selected components; for multiple components
        # this is not the dimension of one connected spectral subspace.
        "selected_spectral_rank_sum": spectral_cluster_rank,
        "spectral_cluster_rank": spectral_cluster_rank,
        "spectral_cluster_component_count": spectral_cluster_component_count,
        "selected_spectral_component_count": spectral_cluster_component_count,
        "spectral_cluster_components": spectral_cluster_components,
        "spectral_cluster_envelope_indices": spectral_cluster_envelope_indices,
        "spectral_cluster_status": spectral_cluster_status,
        "spectral_cluster_boundary_gap_left": spectral_cluster_left_gap,
        "spectral_cluster_boundary_gap_right": spectral_cluster_right_gap,
        "spectral_cluster_resolution_floor": float(spectral_resolution_floor),
        "spectral_cluster_left_boundary_resolution_floor": (
            None if left_boundary_resolution_floor is None
            else float(left_boundary_resolution_floor)
        ),
        "spectral_cluster_right_boundary_resolution_floor": (
            None if right_boundary_resolution_floor is None
            else float(right_boundary_resolution_floor)
        ),
        "overlap_matched_principal_angle_max_radians": float(max(matched_angles)),
        "overlap_matched_principal_angle_min_radians": float(min(matched_angles)),
        "overlap_matched_minimum_singular_value": float(min(matched_singular)),
        "overlap_matched_projector_operator_distance": float(
            np.linalg.norm(matched_projector - baseline_projector, ord=2)
        ),
        "overlap_matched_projector_frobenius_distance": float(
            np.linalg.norm(matched_projector - baseline_projector, ord="fro")
        ),
        "overlap_matched_external_spectral_separation": float(matched_separation),
        "minimum_eigenvalue": float(min(values)),
        "accepted_as_spd": bool(min(values) > 0.0),
        "baseline_external_gap_left": float(left_gap),
        "baseline_external_gap_right": float(right_gap),
    }


def run_perturbation_stability_sweep(
    perturbation_gap_fractions: tuple[float, ...] = (
        0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8
    ),
) -> dict:
    """Controlled symmetric coupling sweep for a rank-2 isolated eigenspace.

    The baseline spectrum is [1, 2, 2, 3]. The target eigenspace is spanned
    by coordinates 1 and 2, with unit external gaps on both sides. Perturb
    either external coordinate into the target block, or both independently.
    This is a deterministic finite-dimensional sensitivity diagnostic.
    """
    if not perturbation_gap_fractions:
        raise ValueError("at least one perturbation fraction is required")
    if any(
        not np.isfinite(value) or value < 0.0 or value >= 1.0
        for value in perturbation_gap_fractions
    ):
        raise ValueError("perturbation fractions must be finite in [0, 1)")

    baseline = np.diag([1.0, 2.0, 2.0, 3.0])
    baseline_subspace = np.eye(4)[:, 1:3]
    baseline_projector = baseline_subspace @ baseline_subspace.T
    gap = 1.0
    directions = ("lower_external_coupling", "upper_external_coupling", "two_sided_coupling")
    records = []
    for fraction in perturbation_gap_fractions:
        epsilon = float(fraction * gap)
        for direction in directions:
            perturbation = np.zeros((4, 4), dtype=np.float64)
            if direction in ("lower_external_coupling", "two_sided_coupling"):
                perturbation[0, 1] = epsilon
                perturbation[1, 0] = epsilon
            if direction in ("upper_external_coupling", "two_sided_coupling"):
                perturbation[2, 3] = epsilon
                perturbation[3, 2] = epsilon
            matrix = baseline + perturbation
            row = _subspace_perturbation_record(
                matrix,
                baseline,
                baseline_subspace,
                baseline_projector,
                pair_index=1,
                dimension=4,
                scale=1.0,
                geometry="diagonal_controlled_coupling",
                gap_ratio=(gap / epsilon if epsilon > 0.0 else None),
                direction_name=direction,
                reference_gap=gap,
                requested_perturbation_norm=epsilon,
                left_gap=gap,
                right_gap=gap,
            )
            angle = float(row["overlap_matched_principal_angle_max_radians"])
            bound_available = bool(epsilon < gap)
            bound = (
                min(1.0, epsilon / (gap - epsilon))
                if bound_available else None
            )
            row.update({
                "perturbation_gap_fraction": float(fraction),
                "davis_kahan_bound_available": bound_available,
                "davis_kahan_sine_bound": bound,
                "observed_sine_max_principal_angle": float(np.sin(angle)),
                "bound_nontrivial": bool(
                    bound_available and bound is not None and bound < 1.0
                ),
                "observed_within_recorded_bound": (
                    None if bound is None
                    else bool(np.sin(angle) <= bound + 1e-12)
                ),
            })
            records.append(row)

    return {
        "status": "NON_FORMAL_DETERMINISTIC_SENSITIVITY_DIAGNOSTIC",
        "baseline_eigenvalues": [1.0, 2.0, 2.0, 3.0],
        "target_rank": 2,
        "baseline_external_gap": gap,
        "perturbation_gap_fractions": list(perturbation_gap_fractions),
        "directions": list(directions),
        "record_count": len(records),
        "records": records,
        "interpretation": (
            "Finite-matrix controlled sensitivity only. The recorded "
            "Davis-Kahan-style envelope is reported for epsilon < gap; "
            "it is nontrivial only when the clipped bound is below one. "
            "This does not certify learned-model capacity or layer growth."
        ),
    }
