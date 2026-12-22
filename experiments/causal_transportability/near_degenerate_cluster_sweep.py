"""Non-formal sensitivity sweep for near-degenerate SVD cluster boundaries.

This is an engineering/numerical diagnostic only. It does not change the
frozen CT-EXP-018 sampler or establish statistical coverage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.causal_transportability.canonical_svd_factor import (
    canonical_factor_from_svd,
)


def _orthogonal_matrix(rng: np.random.Generator, dimension: int) -> np.ndarray:
    raw = rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(raw)
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return q * signs[None, :]


def _projector_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left @ left.T - right @ right.T, ord=2))


def run_sweep(
    *,
    seed: int = 20261222,
    cluster_relative_tolerance: float = 1e-12,
    gap_ratios: tuple[float, ...] = (0.5, 0.9, 1.1, 2.0, 10.0),
    perturbation_gap_fractions: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0),
) -> dict:
    if not np.isfinite(cluster_relative_tolerance) or cluster_relative_tolerance <= 0.0:
        raise ValueError("cluster tolerance must be finite and positive")
    if not gap_ratios or any(not np.isfinite(x) or x <= 0.0 for x in gap_ratios):
        raise ValueError("gap ratios must be finite and positive")
    if not perturbation_gap_fractions or any(
        not np.isfinite(x) or x < 0.0 for x in perturbation_gap_fractions
    ):
        raise ValueError("perturbation fractions must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    q = _orthogonal_matrix(rng, 4)
    # The near-degenerate pair is at eigenvalue 2. The relative threshold is
    # tau * |sigma_start| = 2*tau for this pair.
    threshold_gap = 2.0 * cluster_relative_tolerance
    records = []
    for gap_ratio in gap_ratios:
        gap = gap_ratio * threshold_gap
        eigenvalues = np.array([4.0, 2.0 + gap / 2.0, 2.0 - gap / 2.0, 1.0])
        base = q @ np.diag(eigenvalues) @ q.T
        base_values, base_vectors = np.linalg.eigh(base)
        base_vectors = base_vectors[:, ::-1]
        base_pair = base_vectors[:, 1:3]
        base_single = base_vectors[:, 1:2]
        for perturbation_fraction in perturbation_gap_fractions:
            epsilon = perturbation_fraction * gap
            raw = rng.normal(size=(4, 4))
            symmetric = 0.5 * (raw + raw.T)
            spectral_norm = float(np.linalg.norm(symmetric, ord=2))
            noise = (
                np.zeros_like(base)
                if epsilon == 0.0
                else (epsilon / spectral_norm) * (q @ symmetric @ q.T)
            )
            perturbed = base + noise
            perturbed = 0.5 * (perturbed + perturbed.T)
            perturbed_values, perturbed_vectors = np.linalg.eigh(perturbed)
            perturbed_values = perturbed_values[::-1]
            perturbed_vectors = perturbed_vectors[:, ::-1]
            if float(perturbed_values[-1]) <= 0.0:
                raise ArithmeticError("sensitivity perturbation left the SPD cone")

            factor, _, clusters = canonical_factor_from_svd(
                perturbed,
                cluster_relative_tolerance=cluster_relative_tolerance,
            )
            pair_cluster = next(
                (
                    item for item in clusters
                    if item["start"] <= 1 and item["stop"] >= 3
                ),
                None,
            )
            merged = pair_cluster is not None
            pair = perturbed_vectors[:, 1:3]
            single = perturbed_vectors[:, 1:2]
            residual = float(np.linalg.norm(factor @ factor.T - perturbed, ord="fro"))
            if merged:
                pair_values = perturbed_values[1:3]
                mean = float(np.mean(pair_values))
                expected_residual = float(np.sqrt(np.sum((pair_values - mean) ** 2)))
                observed_spread = float(np.ptp(pair_values))
            else:
                expected_residual = 0.0
                observed_spread = float(abs(perturbed_values[1] - perturbed_values[2]))

            records.append({
                "gap_ratio_to_cluster_threshold": float(gap_ratio),
                "nominal_gap": float(gap),
                "perturbation_fraction_of_gap": float(perturbation_fraction),
                "perturbation_spectral_norm": float(np.linalg.norm(noise, ord=2)),
                "observed_near_pair_gap": float(abs(perturbed_values[1] - perturbed_values[2])),
                "near_pair_gap_ratio_to_threshold": float(
                    abs(perturbed_values[1] - perturbed_values[2]) / threshold_gap
                ),
                "cluster_ranks": [item["rank"] for item in clusters],
                "near_pair_merged": bool(merged),
                "near_pair_cluster_spread": observed_spread,
                "canonical_reconstruction_frobenius": residual,
                "predicted_cluster_mean_reconstruction_frobenius": expected_residual,
                "near_pair_two_dimensional_projector_distance": _projector_distance(
                    base_pair, pair
                ),
                "near_pair_individual_eigenvector_projector_distance": _projector_distance(
                    base_single, single
                ),
            })

    scale_invariance_records = []
    relative_gap = 1e-5
    scale_factors = (1e-8, 1.0, 1e8)
    base_gap = 2.0 * relative_gap
    for scale in scale_factors:
        scaled = scale * np.diag([
            4.0, 2.0 + base_gap / 2.0, 2.0 - base_gap / 2.0, 1.0
        ])
        _, _, scaled_clusters = canonical_factor_from_svd(
            scaled,
            cluster_relative_tolerance=cluster_relative_tolerance,
        )
        _, legacy_values, _ = np.linalg.svd(scaled)
        legacy_groups: list[tuple[int, int]] = []
        legacy_start = 0
        for stop in range(1, len(legacy_values) + 1):
            if stop == len(legacy_values) or (
                abs(float(legacy_values[stop] - legacy_values[legacy_start]))
                > cluster_relative_tolerance
                * max(1.0, abs(float(legacy_values[legacy_start])))
            ):
                legacy_groups.append((legacy_start, stop))
                legacy_start = stop
        scale_invariance_records.append({
            "global_scale_factor": float(scale),
            "near_pair_relative_gap": float(relative_gap),
            "corrected_cluster_ranks": [item["rank"] for item in scaled_clusters],
            "legacy_unit_floor_cluster_ranks": [
                stop - start for start, stop in legacy_groups
            ],
        })

    return {
        "status": "NON_FORMAL_NEAR_DEGENERATE_CLUSTER_BOUNDARY_SWEEP",
        "seed": seed,
        "cluster_relative_tolerance": cluster_relative_tolerance,
        "absolute_gap_threshold_at_eigenvalue_2": threshold_gap,
        "gap_ratios": list(gap_ratios),
        "perturbation_gap_fractions": list(perturbation_gap_fractions),
        "record_count": len(records),
        "records": records,
        "scale_invariance_records": scale_invariance_records,
        "interpretation_boundary": (
            "Deterministic numerical sensitivity diagnostic only. It measures the "
            "declared cluster rule, cluster-mean reconstruction error, and observed "
            "eigenspace movement under controlled symmetric perturbations. It is not "
            "a statistical coverage study or a universal condition-number guarantee."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_sweep(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + chr(10))
    print(json.dumps({
        "status": result["status"],
        "record_count": result["record_count"],
        "merged_count": sum(row["near_pair_merged"] for row in result["records"]),
        "max_reconstruction_frobenius": max(
            row["canonical_reconstruction_frobenius"] for row in result["records"]
        ),
        "max_pair_subspace_projector_distance": max(
            row["near_pair_two_dimensional_projector_distance"]
            for row in result["records"]
        ),
        "max_individual_projector_distance": max(
            row["near_pair_individual_eigenvector_projector_distance"]
            for row in result["records"]
        ),
        "scale_invariance_cluster_ranks": [
            row["corrected_cluster_ranks"]
            for row in result["scale_invariance_records"]
        ],
        "legacy_scale_dependent_cluster_ranks": [
            row["legacy_unit_floor_cluster_ranks"]
            for row in result["scale_invariance_records"]
        ],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
