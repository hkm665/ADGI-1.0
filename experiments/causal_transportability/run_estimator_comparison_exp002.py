"""ADGI-CT-EXP-002: estimator comparison under overlap and measurement stress.

Synthetic known-truth experiment. Not production code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _selection_logistic(z: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, bool]:
    z = np.clip(np.asarray(z, dtype=float), 1e-5, 1 - 1e-5)
    design = np.column_stack([np.ones(len(z)), np.log(z), np.log1p(-z)])
    beta = np.zeros(design.shape[1])
    converged = False
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))
        w = p * (1.0 - p)
        hessian = design.T @ (w[:, None] * design) + 1e-7 * np.eye(design.shape[1])
        step = np.linalg.solve(hessian, design.T @ (labels - p))
        beta += step
        if float(np.max(np.abs(step))) < 1e-9:
            converged = True
            break
    return beta, converged


def _ols(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(z)), z])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coef
    sigma2 = float(residual @ residual) / max(len(y) - 2, 1)
    covariance = sigma2 * np.linalg.pinv(design.T @ design)
    return coef, covariance


def _one_run(seed: int, n_source: int, n_target: int,
             source_beta: tuple[int, int], target_beta: tuple[int, int],
             measurement_noise_sd: float) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    z_source_true = rng.beta(*source_beta, n_source)
    z_target_true = rng.beta(*target_beta, n_target)
    z_source = np.clip(z_source_true + rng.normal(0, measurement_noise_sd, n_source), 1e-4, 1 - 1e-4)
    z_target = np.clip(z_target_true + rng.normal(0, measurement_noise_sd, n_target), 1e-4, 1 - 1e-4)
    treatment = rng.binomial(1, 0.5, n_source)
    outcome_mean = lambda z: 1.0 + 0.8 * z + 0.5 * z**2
    treatment_effect = lambda z: 0.1 + 0.3 * z**2
    outcome = outcome_mean(z_source_true) + treatment * treatment_effect(z_source_true) + rng.normal(0, 1, n_source)

    a, b = target_beta
    truth = 0.1 + 0.3 * (a * (a + 1)) / ((a + b) * (a + b + 1))

    # 1. Standardization: linear treatment-effect model in the observed modifier.
    design = np.column_stack([np.ones(n_source), treatment, z_source, treatment * z_source])
    coef = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ coef
    covariance = (residual @ residual) / max(n_source - 4, 1) * np.linalg.pinv(design.T @ design)
    contrast = np.array([0.0, 1.0, 0.0, float(np.mean(z_target))])
    standardization = float(coef[1] + coef[3] * np.mean(z_target))
    standardization_variance = float(
        contrast @ covariance @ contrast
        + np.var(coef[1] + coef[3] * z_target, ddof=1) / n_target
    )

    # 2. Inverse-odds weighting: estimate f_target(z)/f_source(z) from pooled domains.
    pooled_z = np.concatenate([z_source, z_target])
    domain = np.concatenate([np.zeros(n_source), np.ones(n_target)])
    beta, selection_converged = _selection_logistic(pooled_z, domain)
    clipped_source = np.clip(z_source, 1e-5, 1 - 1e-5)
    selection_design = np.column_stack([
        np.ones(n_source), np.log(clipped_source), np.log1p(-clipped_source)
    ])
    p_target = 1.0 / (1.0 + np.exp(-np.clip(selection_design @ beta, -30, 30)))
    weights = (p_target / np.clip(1.0 - p_target, 1e-10, None)) * n_source / n_target
    weighted_treated = float(np.sum(weights * treatment * outcome) / np.sum(weights * treatment))
    weighted_control = float(np.sum(weights * (1 - treatment) * outcome) / np.sum(weights * (1 - treatment)))
    ipw = weighted_treated - weighted_control
    ipw_influence = (
        (weights * treatment / 0.5) * (outcome - weighted_treated) / np.mean(weights * treatment / 0.5)
        - (weights * (1 - treatment) / 0.5) * (outcome - weighted_control)
        / np.mean(weights * (1 - treatment) / 0.5)
    )
    ipw_variance = float(np.var(ipw_influence, ddof=1) / n_source)

    # 3. Doubly robust transported ATE: target outcome-model mean plus weighted source residual correction.
    coef_treated, _ = _ols(z_source[treatment == 1], outcome[treatment == 1])
    coef_control, _ = _ols(z_source[treatment == 0], outcome[treatment == 0])
    pred_treated_target = coef_treated[0] + coef_treated[1] * z_target
    pred_control_target = coef_control[0] + coef_control[1] * z_target
    pred_treated_source = coef_treated[0] + coef_treated[1] * z_source
    pred_control_source = coef_control[0] + coef_control[1] * z_source
    residual_correction = weights * (
        treatment / 0.5 * (outcome - pred_treated_source)
        - (1 - treatment) / 0.5 * (outcome - pred_control_source)
    )
    dr = float(np.mean(pred_treated_target - pred_control_target) + np.mean(residual_correction))
    dr_variance = float(
        np.var(pred_treated_target - pred_control_target, ddof=1) / n_target
        + np.var(residual_correction, ddof=1) / n_source
    )

    ess = float(weights.sum() ** 2 / np.sum(weights**2))
    max_weight = float(np.max(weights))
    abstain = ess < 100.0 or not selection_converged
    estimates = {
        "standardization": standardization,
        "inverse_odds_weighting": float(ipw),
        "doubly_robust": dr,
    }
    variances = {
        "standardization": max(standardization_variance, 0.0),
        "inverse_odds_weighting": max(ipw_variance, 0.0),
        "doubly_robust": max(dr_variance, 0.0),
    }
    intervals = {
        name: [float(value - 1.96 * np.sqrt(variances[name])),
               float(value + 1.96 * np.sqrt(variances[name]))]
        for name, value in estimates.items()
    }
    return {
        "seed": seed, "truth": float(truth),
        "estimates": estimates, "variances": variances, "ci95": intervals,
        "selection_model_converged": selection_converged,
        "weight_ess": ess, "max_weight": max_weight,
        "gate_status": "ABSTAIN_OVERLAP_ESS_BELOW_100" if ess < 100.0
                       else ("ABSTAIN_SELECTION_MODEL_NONCONVERGENCE" if not selection_converged
                             else "ESTIMATION_ALLOWED_WITH_ASSUMPTIONS"),
    }


SCENARIOS = {
    "moderate_shift": {
        "n_source": 6000, "n_target": 6000, "source_beta": [2, 2],
        "target_beta": [4, 2], "measurement_noise_sd": 0.0,
    },
    "severe_shift": {
        "n_source": 6000, "n_target": 6000, "source_beta": [2, 5],
        "target_beta": [5, 2], "measurement_noise_sd": 0.0,
    },
    "severe_shift_small_source": {
        "n_source": 1000, "n_target": 6000, "source_beta": [2, 5],
        "target_beta": [5, 2], "measurement_noise_sd": 0.0,
    },
    "measurement_error": {
        "n_source": 6000, "n_target": 6000, "source_beta": [2, 2],
        "target_beta": [4, 2], "measurement_noise_sd": 0.2,
    },
}


def run_experiment(replicates: int = 200, seed: int = 20261223,
                   code_commit: str = "UNBOUND_LOCAL_WORKTREE") -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates must be >=1")
    all_records: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    for scenario, cfg in SCENARIOS.items():
        rows = [
            _one_run(seed + i, cfg["n_source"], cfg["n_target"],
                     tuple(cfg["source_beta"]), tuple(cfg["target_beta"]),
                     cfg["measurement_noise_sd"])
            for i in range(replicates)
        ]
        all_records[scenario] = rows
        truth = rows[0]["truth"]
        summary: dict[str, Any] = {
            "replicates": replicates, "truth": truth,
            "median_weight_ess": float(np.median([r["weight_ess"] for r in rows])),
            "p10_weight_ess": float(np.quantile([r["weight_ess"] for r in rows], 0.1)),
            "median_max_weight": float(np.median([r["max_weight"] for r in rows])),
            "overlap_abstention_rate_ess_lt_100": float(np.mean([r["weight_ess"] < 100.0 for r in rows])),
            "selection_model_nonconvergence_rate": float(np.mean([not r["selection_model_converged"] for r in rows])),
        }
        for method in ("standardization", "inverse_odds_weighting", "doubly_robust"):
            values = np.array([r["estimates"][method] for r in rows])
            variances = np.array([r["variances"][method] for r in rows])
            lower = values - 1.96 * np.sqrt(variances)
            upper = values + 1.96 * np.sqrt(variances)
            summary[method] = {
                "mean": float(values.mean()),
                "bias": float((values - truth).mean()),
                "rmse": float(np.sqrt(np.mean((values - truth) ** 2))),
                "ci95_coverage": float(np.mean((lower <= truth) & (truth <= upper))),
                "mean_ci_width": float(np.mean(upper - lower)),
                "mean_estimate_when_gate_abstains": float(np.mean([
                    r["estimates"][method] for r in rows if r["weight_ess"] < 100.0
                ])) if any(r["weight_ess"] < 100.0 for r in rows) else None,
            }
        summaries[scenario] = summary

    source_path = Path(__file__).resolve()
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path.exists() else None
    return {
        "experiment": "ADGI-CT-EXP-002",
        "title": "Estimator comparison under covariate overlap and measurement error",
        "code_commit": code_commit, "source_sha256": digest,
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        "seed": seed, "replicates_per_scenario": replicates,
        "scenario_design": SCENARIOS, "summaries": summaries,
        "replicate_records": all_records,
        "limitations": [
            "Synthetic randomized source trial; no unmeasured treatment confounding.",
            "One continuous effect modifier with a quadratic true treatment effect.",
            "Outcome and selection nuisance models are intentionally low-dimensional; results are design-specific.",
            "The measurement-error scenario has no calibration data supplied to estimators.",
            "The ESS<100 abstention threshold is a preregistered operational gate for this benchmark, not a universal statistical constant.",
            "Normal intervals use plug-in variance estimates and are not uniformly reliable under extreme weights.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/causal_transportability/ct_exp_002_results.json"))
    args = parser.parse_args()
    if len(args.code_commit) != 40 or any(c not in "0123456789abcdef" for c in args.code_commit.lower()):
        parser.error("--code-commit must be a 40-character hexadecimal Git SHA")
    result = run_experiment(args.replicates, args.seed, args.code_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": result["experiment"], "summaries": result["summaries"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
