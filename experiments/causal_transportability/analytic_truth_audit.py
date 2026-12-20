"""Independent closed-form audit of the frozen Gaussian DGP analytic truths.

The formulas below are implemented independently of run_mmd_exp010's truth helpers.
The helper comparison is a guard against drift in the frozen DGP implementation.
"""
from __future__ import annotations

import numpy as np

BETA = 0.20
BANDWIDTHS = (1.0, 2.0)
SCENARIOS = {
    "moderate": ("moderate",),
    "severe": ("severe",),
    "severe_small_source": ("severe",),
}


def frozen_covariance(kind: str) -> np.ndarray:
    if kind == "source":
        off_diagonal, diagonal = 0.35, (1.0, 1.0, 1.0, 1.0)
    elif kind == "moderate":
        off_diagonal, diagonal = 0.45, (1.2, 0.9, 1.1, 0.8)
    elif kind == "severe":
        off_diagonal, diagonal = 0.30, (1.8, 0.65, 1.5, 0.7)
    else:
        raise ValueError(f"unknown frozen covariance kind: {kind}")
    matrix = np.full((4, 4), off_diagonal, dtype=float)
    np.fill_diagonal(matrix, diagonal)
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] <= 0:
        raise ArithmeticError(f"frozen {kind} covariance is not positive definite")
    return matrix


def _quadratic_gaussian_expectation(covariance: np.ndarray, scale: float) -> float:
    """E[exp(-||X||^2/(2 scale))] for X~N(0,covariance)."""
    eigenvalues = np.linalg.eigvalsh(np.asarray(covariance, dtype=float))
    if scale <= 0 or np.any(eigenvalues <= 0):
        raise ValueError("positive scale and positive-definite covariance required")
    return float(np.prod(1.0 + eigenvalues / scale) ** -0.5)


def independent_gaussian_ate(covariance: np.ndarray, ell: float) -> float:
    # Integrate beta*exp(-||x||^2/(2 ell^2)) against the Gaussian density.
    return BETA * _quadratic_gaussian_expectation(covariance, ell * ell)


def independent_population_rbf_mmd(
    source_covariance: np.ndarray, target_covariance: np.ndarray, ell: float
) -> float:
    # For independent Gaussians, X-X' has covariance 2*Sigma and X-Y
    # has covariance Sigma_source+Sigma_target. Apply the same quadratic
    # Gaussian integral to the three terms in E[k(X,X')]+E[k(Y,Y')]-2E[k(X,Y)].
    scale = ell * ell
    source_term = _quadratic_gaussian_expectation(2.0 * source_covariance, scale)
    target_term = _quadratic_gaussian_expectation(2.0 * target_covariance, scale)
    cross_term = _quadratic_gaussian_expectation(source_covariance + target_covariance, scale)
    squared = source_term + target_term - 2.0 * cross_term
    if squared < -2e-12:
        raise ArithmeticError(f"independent population MMD squared is negative: {squared}")
    return float(np.sqrt(max(0.0, squared)))


def truth_for(scenario: str, ell: float) -> dict:
    if scenario not in SCENARIOS or ell not in BANDWIDTHS:
        raise ValueError(f"unknown frozen truth cell: {scenario}|ell={ell}")
    source_cov = frozen_covariance("source")
    target_kind = SCENARIOS[scenario][0]
    target_cov = frozen_covariance(target_kind)
    return {
        "source_ate_truth": independent_gaussian_ate(source_cov, ell),
        "target_ate_truth": independent_gaussian_ate(target_cov, ell),
        "population_mmd": independent_population_rbf_mmd(source_cov, target_cov, ell),
    }


def audit_against_frozen_dgp(atol: float = 2e-12) -> dict:
    """Compare independent derivations with the frozen implementation helpers."""
    from experiments.causal_transportability.run_mmd_exp010 import (
        covariance as implementation_covariance,
        gaussian_ate,
        gaussian_rbf_mmd,
    )

    for kind in ("source", "moderate", "severe"):
        if not np.allclose(
            frozen_covariance(kind), implementation_covariance(kind), rtol=0.0, atol=0.0
        ):
            raise AssertionError(f"frozen covariance parameter drift detected for {kind}")

    checked = {}
    for scenario, (target_kind,) in SCENARIOS.items():
        for ell in BANDWIDTHS:
            expected = truth_for(scenario, ell)
            target_cov = frozen_covariance(target_kind)
            helper = {
                "source_ate_truth": gaussian_ate(frozen_covariance("source"), ell),
                "target_ate_truth": gaussian_ate(target_cov, ell),
                "population_mmd": gaussian_rbf_mmd(frozen_covariance("source"), target_cov, ell),
            }
            for name, value in expected.items():
                if not np.isclose(value, helper[name], rtol=0.0, atol=atol):
                    raise AssertionError(
                        f"{scenario}|ell={ell} {name} mismatch: independent={value}, helper={helper[name]}"
                    )
            checked[f"{scenario}|ell={ell:g}"] = expected
    return {
        "status": "INDEPENDENT_GAUSSIAN_TRUTHS_MATCH_FROZEN_HELPERS",
        "cells_checked": len(checked),
        "atol": atol,
        "truths": checked,
    }
