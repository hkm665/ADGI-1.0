"""Small paired CT-EXP-018 versus McDiarmid pilot; not a formal coverage study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.causal_transportability.hilbert_empirical_bernstein import (
    hilbert_empirical_bernstein_mmd,
    rbf_gram,
)
from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD,
    BETA,
    SCENARIOS,
    covariance,
    draw_replicate,
    empirical_rbf_mmd,
    gaussian_ate,
    gaussian_rbf_mmd,
    mmd_upper_bound,
    source_ate_interval,
    target_interval,
)

# These orders participate in the replicate seed mapping. Keep them explicit:
# scenario_index and bandwidth are part of data_seed, so dict reordering must
# never silently remap a preregistered cell to a different random stream.
PRESPECIFIED_SCENARIO_ORDER = ("moderate", "severe", "severe_small_source")
PRESPECIFIED_BANDWIDTHS = (1.0, 2.0)


def _draw_subsample_indices(
    n_source: int, n_target: int, subsample: int, data_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ordered, no-replacement indices using a value-independent PCG64 seed."""
    if n_source < 1 or n_target < 1 or subsample < 1:
        raise ValueError("sample sizes and subsample must be positive")
    rng = np.random.Generator(np.random.PCG64(int(data_seed) + 91_337))
    ns, nt = min(subsample, n_source), min(subsample, n_target)
    source_indices = rng.choice(n_source, size=ns, replace=False)
    target_indices = rng.choice(n_target, size=nt, replace=False)
    return source_indices, target_indices


def _radius_diagnostics(domain_result: dict, *, c1: float = 0.5) -> dict:
    """Decompose the reported radius and summarize predictable-weight cap use."""
    lambdas = np.asarray(domain_result["lambdas"], dtype=float)
    residual_sq = np.asarray(domain_result["residual_sq"], dtype=float)
    raw_lambdas = np.asarray(domain_result["raw_lambdas"], dtype=float)
    alpha = float(domain_result["alpha"])
    bound = float(domain_result["bound"])
    smoothness = float(domain_result["smoothness"])
    total_lambda = float(np.sum(lambdas))
    psi = -np.log1p(-lambdas) - lambdas
    residual_component = smoothness * float(np.dot(psi, residual_sq)) / (4.0 * bound * total_lambda)
    log_component = smoothness * 4.0 * bound * float(np.log(2.0 / alpha)) / total_lambda
    return {
        "lambda_cap_hit_fraction": float(np.mean(lambdas >= c1 - 1e-12)),
        "lambda_mean": float(np.mean(lambdas)),
        "lambda_min": float(np.min(lambdas)),
        "lambda_max": float(np.max(lambdas)),
        "raw_lambda_mean": float(np.mean(raw_lambdas)),
        "raw_lambda_min": float(np.min(raw_lambdas)),
        "raw_lambda_max": float(np.max(raw_lambdas)),
        "raw_lambda_to_cap_mean": float(np.mean(raw_lambdas / c1)),
        "raw_lambda_to_cap_max": float(np.max(raw_lambdas / c1)),
        "raw_lambda_overshoot_fraction": float(np.mean(raw_lambdas > c1)),
        "radius_residual_component": residual_component,
        "radius_log_component": log_component,
        "radius_component_sum": residual_component + log_component,
    }


def run_pilot(replicates: int = 30, seed: int = 20261220, subsample: int = 512, *, on_record=None, progress=None) -> dict:
    if replicates < 5 or subsample < 64:
        raise ValueError("pilot requires at least five replicates and subsample >=64")
    source_cov = covariance("source")
    if set(SCENARIOS) != set(PRESPECIFIED_SCENARIO_ORDER):
        raise RuntimeError("scenario definitions differ from the frozen CT-EXP-018 cell schedule")
    groups = {}
    for scenario_index, scenario in enumerate(PRESPECIFIED_SCENARIO_ORDER):
        cfg = SCENARIOS[scenario]
        for ell in PRESPECIFIED_BANDWIDTHS:
            source_truth = gaussian_ate(source_cov, ell)
            target_truth = gaussian_ate(covariance(cfg["target_cov"]), ell)
            mmd_truth = gaussian_rbf_mmd(source_cov, covariance(cfg["target_cov"]), ell)
            records = []
            for replicate in range(replicates):
                data_seed = seed + scenario_index * 1_000_000 + int(ell * 1000) * 10_000 + replicate
                if progress is not None:
                    progress.clear()
                    progress.update({"cell": f"{scenario}|ell={ell:g}", "replicate": replicate, "data_seed": data_seed})
                xs, xt, treatment, observed = draw_replicate(data_seed, cfg, ell)
                si, ti = _draw_subsample_indices(
                    len(xs), len(xt), subsample, data_seed
                )
                ns, nt = len(si), len(ti)
                x_s, x_t = xs[si], xt[ti]

                d_hat = empirical_rbf_mmd(x_s, x_t, ell)
                old_upper = mmd_upper_bound(d_hat, ns, nt, alpha=ALPHA_MMD)
                candidate = hilbert_empirical_bernstein_mmd(
                    rbf_gram(x_s, bandwidth=ell),
                    rbf_gram(x_t, bandwidth=ell),
                    rbf_gram(x_s, x_t, bandwidth=ell),
                    ALPHA_MMD,
                )
                new_upper = candidate["mmd_upper"]
                source_diag = _radius_diagnostics(candidate["source"])
                target_diag = _radius_diagnostics(candidate["target"])

                source_estimate, source_low, source_high, source_alpha = source_ate_interval(observed, treatment)
                old_low, old_high = target_interval(
                    source_low, source_high, old_upper, BETA, drift_bound=0.0
                )
                new_low, new_high = target_interval(
                    source_low, source_high, new_upper, BETA, drift_bound=0.0
                )
                records.append({
                    "replicate": replicate,
                    "data_seed": data_seed,
                    "source_ate_truth": source_truth,
                    "target_ate_truth": target_truth,
                    "source_ate_estimate": source_estimate,
                    "source_ate_low": source_low,
                    "source_ate_high": source_high,
                    "source_ate_radius": source_alpha,
                    "old_target_low": old_low,
                    "old_target_high": old_high,
                    "candidate_target_low": new_low,
                    "candidate_target_high": new_high,
                    "population_mmd": mmd_truth,
                    "old_mmd_upper": old_upper,
                    "candidate_mmd_upper": new_upper,
                    "old_mmd_covers": old_upper >= mmd_truth,
                    "candidate_mmd_covers": new_upper >= mmd_truth,
                    "old_target_covers": old_low <= target_truth <= old_high,
                    "candidate_target_covers": new_low <= target_truth <= new_high,
                    "old_target_width": old_high - old_low,
                    "candidate_target_width": new_high - new_low,
                    "weighted_empirical_mmd": candidate["weighted_empirical_mmd"],
                    "candidate_source_radius": candidate["source_radius"],
                    "candidate_target_radius": candidate["target_radius"],
                    "candidate_source_radius_diagnostics": source_diag,
                    "candidate_target_radius_diagnostics": target_diag,
                })
                if on_record is not None:
                    on_record(f"{scenario}|ell={ell:g}", records[-1])

            old_cov = np.mean([r["old_mmd_covers"] for r in records])
            new_cov = np.mean([r["candidate_mmd_covers"] for r in records])
            groups[f"{scenario}|ell={ell:g}"] = {
                "replicates": replicates,
                "population_mmd": mmd_truth,
                "old_mmd_coverage": float(old_cov),
                "candidate_mmd_coverage": float(new_cov),
                "old_target_coverage": float(np.mean([r["old_target_covers"] for r in records])),
                "candidate_target_coverage": float(np.mean([r["candidate_target_covers"] for r in records])),
                "mean_old_mmd_upper": float(np.mean([r["old_mmd_upper"] for r in records])),
                "mean_candidate_mmd_upper": float(np.mean([r["candidate_mmd_upper"] for r in records])),
                "mean_old_target_width": float(np.mean([r["old_target_width"] for r in records])),
                "mean_candidate_target_width": float(np.mean([r["candidate_target_width"] for r in records])),
                "mean_paired_width_change_candidate_minus_old": float(np.mean([
                    r["candidate_target_width"] - r["old_target_width"] for r in records
                ])),
                "mean_source_lambda_cap_hit_fraction": float(np.mean([r["candidate_source_radius_diagnostics"]["lambda_cap_hit_fraction"] for r in records])),
                "mean_source_raw_lambda_to_cap": float(np.mean([r["candidate_source_radius_diagnostics"]["raw_lambda_to_cap_mean"] for r in records])),
                "max_source_raw_lambda_to_cap": float(np.max([r["candidate_source_radius_diagnostics"]["raw_lambda_to_cap_max"] for r in records])),
                "mean_target_raw_lambda_to_cap": float(np.mean([r["candidate_target_radius_diagnostics"]["raw_lambda_to_cap_mean"] for r in records])),
                "max_target_raw_lambda_to_cap": float(np.max([r["candidate_target_radius_diagnostics"]["raw_lambda_to_cap_max"] for r in records])),
                "mean_target_lambda_cap_hit_fraction": float(np.mean([r["candidate_target_radius_diagnostics"]["lambda_cap_hit_fraction"] for r in records])),
                "mean_source_radius_residual_component": float(np.mean([r["candidate_source_radius_diagnostics"]["radius_residual_component"] for r in records])),
                "mean_source_radius_log_component": float(np.mean([r["candidate_source_radius_diagnostics"]["radius_log_component"] for r in records])),
                "mean_target_radius_residual_component": float(np.mean([r["candidate_target_radius_diagnostics"]["radius_residual_component"] for r in records])),
                "mean_target_radius_log_component": float(np.mean([r["candidate_target_radius_diagnostics"]["radius_log_component"] for r in records])),
                "records": records,
            }
    return {
        "experiment": "CT-EXP-018-PILOT",
        "status": "EXPLORATORY_NOT_FORMAL_COVERAGE_VALIDATION",
        "seed": seed,
        "replicates_per_cell": replicates,
        "subsample_per_domain": subsample,
        "alpha_mmd": ALPHA_MMD,
        "kernel": "fixed RBF bandwidth ell per prespecified cell",
        "results": groups,
        "limitations": [
            "Small pilot is for implementation and comparative signal only.",
            "Monte Carlo coverage estimates at this replicate count are not coverage certification.",
            "Synthetic DGP has exact conditional-effect invariance by construction.",
            "No formal simulation or production-bound replacement is authorized.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--subsample", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_pilot(args.replicates, args.seed, args.subsample)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
