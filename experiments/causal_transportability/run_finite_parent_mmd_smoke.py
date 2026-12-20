"""Non-formal full-parent RBF integration and resource smoke for CT-EXP-018.

This runner exercises the research-only nested-sampling MMD adapter on two
frozen synthetic scenarios. It is not a coverage study and never changes the
preregistered candidate or production fallback.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from experiments.causal_transportability.finite_population_martingale_audit import (
    finite_population_martingale_population_mmd_from_features,
    full_parent_hilbert_eb_population_mmd_from_grams,
)
from experiments.causal_transportability.hilbert_empirical_bernstein import rbf_gram
from experiments.causal_transportability.run_hilbert_eb_pilot import (
    _draw_subsample_indices,
)
from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD,
    BETA,
    SCENARIOS,
    covariance,
    draw_replicate,
    gaussian_rbf_mmd,
)



def _array_sha256(values: np.ndarray) -> str:
    """Stable fingerprint of a canonical contiguous float64 array."""
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _numerical_environment() -> dict:
    """Capture numerical runtime and covariance-factor provenance."""
    config_stream = io.StringIO()
    with contextlib.redirect_stdout(config_stream):
        np.show_config()
    runtime_stream = io.StringIO()
    with contextlib.redirect_stdout(runtime_stream):
        show_runtime = getattr(np, "show_runtime", None)
        if show_runtime is None:
            print("numpy.show_runtime unavailable")
        else:
            show_runtime()
    try:
        from threadpoolctl import threadpool_info
        threadpool_runtime = threadpool_info()
    except ImportError:
        threadpool_runtime = []
    covariance_kinds = ("source", "moderate", "severe")
    covariance_metadata = {}
    for kind in covariance_kinds:
        matrix = covariance(kind)
        covariance_metadata[kind] = {
            "matrix_sha256": _array_sha256(matrix),
            "cholesky_sha256": _array_sha256(np.linalg.cholesky(matrix)),
            "eigenvalues": np.linalg.eigvalsh(matrix).tolist(),
        }
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "rng_bit_generator": type(np.random.default_rng(0).bit_generator).__name__,
        "multivariate_normal_method": "numpy Generator.multivariate_normal default (svd)",
        "numpy_build_config": config_stream.getvalue(),
        "numpy_runtime_config": runtime_stream.getvalue(),
        "threadpool_runtime": threadpool_runtime,
        "covariance_provenance": covariance_metadata,
    }

def _eb_radius_components(result: dict, bound: float, alpha: float, cap: float) -> dict:
    lambdas = [float(value) for value in result["lambdas"]]
    residuals = [float(value) for value in result["residual_sq"]]
    total_lambda = sum(lambdas)
    psi_residual_sum = sum(
        (-math.log1p(-lam) - lam) * residual
        for lam, residual in zip(lambdas, residuals)
    )
    cap_flags = [lam >= cap - 1e-12 for lam in lambdas]
    cap_run_lengths = []
    current_run = 0
    for hit in cap_flags:
        if hit:
            current_run += 1
        elif current_run:
            cap_run_lengths.append(current_run)
            current_run = 0
    if current_run:
        cap_run_lengths.append(current_run)
    raw_lambdas = np.asarray(result["raw_lambdas"], dtype=float)
    residual_values = np.asarray(residuals, dtype=float)
    quantiles = (0.10, 0.50, 0.90, 0.99)
    return {
        "raw_lambda_first": float(raw_lambdas[0]),
        "raw_lambda_quantiles": {
            str(int(q * 100)): float(np.quantile(raw_lambdas, q)) for q in quantiles
        },
        "raw_lambda_max": float(np.max(raw_lambdas)),
        "residual_sq_quantiles": {
            str(int(q * 100)): float(np.quantile(residual_values, q)) for q in quantiles
        },
        "residual_sq_max": float(np.max(residual_values)),
        "cap_hit_fraction": sum(cap_flags) / len(cap_flags),
        "cap_hit_run_count": len(cap_run_lengths),
        "max_cap_hit_run": max(cap_run_lengths, default=0),
        "residual_radius_component": psi_residual_sum / (4.0 * bound * total_lambda),
        "log_radius_component": 4.0 * bound * math.log(2.0 / alpha) / total_lambda,
    }


def run_smoke(seed: int = 20261220, subsample: int = 512) -> dict:
    if subsample < 64:
        raise ValueError("subsample must be at least 64")
    scenario_names = ("moderate", "severe_small_source")
    c1_grid = (0.5, 0.75, 0.8)
    records = []
    for scenario in scenario_names:
        scenario_index = list(SCENARIOS).index(scenario)
        config = SCENARIOS[scenario]
        ell = 1.0
        data_seed = seed + scenario_index * 1_000_000 + int(ell * 1000) * 10_000
        source, target, _, _ = draw_replicate(data_seed, config, ell)
        source_indices, target_indices = _draw_subsample_indices(
            len(source), len(target), subsample, data_seed
        )
        truth = gaussian_rbf_mmd(
            covariance("source"), covariance(config["target_cov"]), ell
        )
        for c1 in c1_grid:
            started = time.perf_counter()
            result = finite_population_martingale_population_mmd_from_features(
                source,
                target,
                source_indices,
                target_indices,
                ALPHA_MMD,
                bandwidth=ell,
                bound=1.0,
                c1=c1,
            )
            elapsed = time.perf_counter() - started
            peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            values = (
                result["population_mmd_upper"],
                result["finite_parent_mmd_upper"],
                result["source_outer_parent_radius"],
                result["target_outer_parent_radius"],
                result["full_parent_empirical_mmd_alternative"]["population_mmd_upper"],
            )
            if not all(value >= 0.0 and value < float("inf") for value in values):
                raise ArithmeticError("finite-parent integration returned a non-finite bound")
            inner = result["inner"]
            full_parent = result["full_parent_empirical_mmd_alternative"]
            records.append(
                {
                    "scenario": scenario,
                    "c1": c1,
                    "bandwidth": ell,
                    "n_source_parent": len(source),
                    "n_target_parent": len(target),
                    "n_source_selected": len(source_indices),
                    "n_target_selected": len(target_indices),
                    "wall_seconds": elapsed,
                    "peak_process_rss_mib": peak_rss_mib,
                    "gram_storage_bytes": result["gram_storage_bytes"],
                    "gram_storage_mib": result["gram_storage_mib"],
                    "weighted_empirical_mmd": inner["weighted_empirical_mmd"],
                    "source_inner_martingale_radius": inner["source"]["martingale_radius"],
                    "target_inner_martingale_radius": inner["target"]["martingale_radius"],
                    "source_inner_drift_envelope": inner["source"]["drift_envelope"],
                    "target_inner_drift_envelope": inner["target"]["drift_envelope"],
                    "source_exact_weighted_drift": inner["source"]["exact_weighted_drift_diagnostic"],
                    "target_exact_weighted_drift": inner["target"]["exact_weighted_drift_diagnostic"],
                    "source_drift_correction_method": inner["source"]["drift_correction_method"],
                    "target_drift_correction_method": inner["target"]["drift_correction_method"],
                    "finite_parent_mmd_upper": result["finite_parent_mmd_upper"],
                    "outer_method": result["outer_method"],
                    "source_outer_parent_radius": result["source_outer_parent_radius"],
                    "target_outer_parent_radius": result["target_outer_parent_radius"],
                    "source_outer_parent_radius_mcdiarmid": result["source_outer_parent_radius_mcdiarmid"],
                    "target_outer_parent_radius_mcdiarmid": result["target_outer_parent_radius_mcdiarmid"],
                    "source_outer_parent_radius_hilbert_eb": result["source_outer_parent_radius_hilbert_eb"],
                    "target_outer_parent_radius_hilbert_eb": result["target_outer_parent_radius_hilbert_eb"],
                    "source_outer_exact_weighted_center_shift": result["source_outer_exact_weighted_center_shift"],
                    "target_outer_exact_weighted_center_shift": result["target_outer_exact_weighted_center_shift"],
                    "population_mmd_truth": truth,
                    "population_mmd_upper": result["population_mmd_upper"],
                    "population_mmd_upper_mcdiarmid": result["population_mmd_upper_mcdiarmid"],
                    "population_mmd_upper_hilbert_eb_exact_shift": result["population_mmd_upper_hilbert_eb_exact_shift"],
                    "population_mmd_upper_capped": result["population_mmd_upper_capped"],
                    "population_mmd_upper_gap": result["population_mmd_upper"] - truth,
                    "target_ate_one_sided_expansion_capped": BETA * result["population_mmd_upper_capped"],
                    "full_parent_empirical_mmd": full_parent["full_parent_empirical_mmd"],
                    "full_parent_population_mmd_upper": full_parent["population_mmd_upper"],
                    "full_parent_population_mmd_upper_gap": full_parent["population_mmd_upper"] - truth,
                    "full_parent_source_outer_radius": full_parent["source_outer_radius"],
                    "full_parent_target_outer_radius": full_parent["target_outer_radius"],
                    "full_parent_source_center_shift": full_parent["source_exact_weighted_center_shift"],
                    "full_parent_target_center_shift": full_parent["target_exact_weighted_center_shift"],
                    "full_parent_target_ate_one_sided_expansion": BETA * full_parent["population_mmd_upper"],
                }
            )

        # Isolate c2 while holding c1 and the parent data/indices fixed.
        for c2 in (0.125, 0.25, 0.5):
            started = time.perf_counter()
            result = finite_population_martingale_population_mmd_from_features(
                source,
                target,
                source_indices,
                target_indices,
                ALPHA_MMD,
                bandwidth=ell,
                bound=1.0,
                c1=0.5,
                c2=c2,
            )
            elapsed = time.perf_counter() - started
            full_parent = result["full_parent_empirical_mmd_alternative"]
            inner = result["inner"]
            parent_source_parts = _eb_radius_components(
                full_parent["source"], 1.0, ALPHA_MMD / 2.0, 0.5
            )
            parent_target_parts = _eb_radius_components(
                full_parent["target"], 1.0, ALPHA_MMD / 2.0, 0.5
            )
            inner_source_parts = _eb_radius_components(
                inner["source"]["martingale_result"], 2.0, ALPHA_MMD / 2.0, 0.5
            )
            inner_target_parts = _eb_radius_components(
                inner["target"]["martingale_result"], 2.0, ALPHA_MMD / 2.0, 0.5
            )
            records.append(
                {
                    "scenario": scenario,
                    "sensitivity": "c2_at_fixed_c1_0.5",
                    "c1": 0.5,
                    "c2": c2,
                    "bandwidth": ell,
                    "n_source_parent": len(source),
                    "n_target_parent": len(target),
                    "n_source_selected": len(source_indices),
                    "n_target_selected": len(target_indices),
                    "wall_seconds": elapsed,
                    "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "gram_storage_bytes": result["gram_storage_bytes"],
                    "gram_storage_mib": result["gram_storage_mib"],
                    "source_inner_radius": inner["source"]["martingale_radius"],
                    "target_inner_radius": inner["target"]["martingale_radius"],
                    "source_inner_raw_lambda_first": inner_source_parts["raw_lambda_first"],
                    "target_inner_raw_lambda_first": inner_target_parts["raw_lambda_first"],
                    "source_inner_cap_hit_fraction": inner_source_parts["cap_hit_fraction"],
                    "target_inner_cap_hit_fraction": inner_target_parts["cap_hit_fraction"],
                    "source_inner_residual_radius_component": inner_source_parts["residual_radius_component"],
                    "target_inner_residual_radius_component": inner_target_parts["residual_radius_component"],
                    "source_inner_log_radius_component": inner_source_parts["log_radius_component"],
                    "target_inner_log_radius_component": inner_target_parts["log_radius_component"],
                    "source_outer_hilbert_eb_radius": result["source_outer_hilbert_eb_radius"],
                    "target_outer_hilbert_eb_radius": result["target_outer_hilbert_eb_radius"],
                    "source_outer_exact_center_shift": result["source_outer_exact_weighted_center_shift"],
                    "target_outer_exact_center_shift": result["target_outer_exact_weighted_center_shift"],
                    "nested_population_mmd_upper": result["population_mmd_upper"],
                    "full_parent_empirical_mmd": full_parent["full_parent_empirical_mmd"],
                    "full_parent_population_mmd_upper": full_parent["population_mmd_upper"],
                    "full_parent_source_eb_radius": full_parent["source_hilbert_eb_radius"],
                    "full_parent_target_eb_radius": full_parent["target_hilbert_eb_radius"],
                    "full_parent_source_raw_lambda_first": parent_source_parts["raw_lambda_first"],
                    "full_parent_target_raw_lambda_first": parent_target_parts["raw_lambda_first"],
                    "full_parent_source_cap_hit_fraction": parent_source_parts["cap_hit_fraction"],
                    "full_parent_target_cap_hit_fraction": parent_target_parts["cap_hit_fraction"],
                    "full_parent_source_residual_radius_component": parent_source_parts["residual_radius_component"],
                    "full_parent_target_residual_radius_component": parent_target_parts["residual_radius_component"],
                    "full_parent_source_log_radius_component": parent_source_parts["log_radius_component"],
                    "full_parent_target_log_radius_component": parent_target_parts["log_radius_component"],
                    "full_parent_source_center_shift": full_parent["source_exact_weighted_center_shift"],
                    "full_parent_target_center_shift": full_parent["target_exact_weighted_center_shift"],
                    "population_mmd_truth": truth,
                    "full_parent_population_mmd_upper_gap": full_parent["population_mmd_upper"] - truth,
                    "status": "ENGINEERING_SENSITIVITY_NOT_COVERAGE_EVIDENCE",
                }
            )
    # Nested-prefix parent-size sweep isolates where c2 changes the
    # fraction of predictable lambda proposals that hit the c1 cap.
    size_grid = (1024, 1536, 2048, 2816)
    max_size = max(size_grid)
    base_config = dict(SCENARIOS["moderate"])
    base_config["n_source"] = max_size
    base_config["n_target"] = max_size
    size_seed = seed + 77_000_000
    max_source, max_target, _, _ = draw_replicate(size_seed, base_config, 1.0)
    max_kss = rbf_gram(max_source, bandwidth=1.0)
    max_ktt = rbf_gram(max_target, bandwidth=1.0)
    max_kst = rbf_gram(max_source, max_target, bandwidth=1.0)
    sample_size_records = []
    for n in size_grid:
        kss = max_kss[:n, :n]
        ktt = max_ktt[:n, :n]
        kst = max_kst[:n, :n]
        for c2 in (0.125, 0.25, 0.5):
            started = time.perf_counter()
            result = full_parent_hilbert_eb_population_mmd_from_grams(
                kss, ktt, kst, ALPHA_MMD, bound=1.0, c1=0.5, c2=c2
            )
            elapsed = time.perf_counter() - started
            source_parts = _eb_radius_components(
                result["source"], 1.0, ALPHA_MMD / 2.0, 0.5
            )
            target_parts = _eb_radius_components(
                result["target"], 1.0, ALPHA_MMD / 2.0, 0.5
            )
            sample_size_records.append(
                {
                    "scenario": "moderate_nested_prefix",
                    "parent_size_per_domain": n,
                    "c1": 0.5,
                    "c2": c2,
                    "raw_lambda_first_source": source_parts["raw_lambda_first"],
                    "raw_lambda_first_target": target_parts["raw_lambda_first"],
                    "source_cap_hit_fraction": source_parts["cap_hit_fraction"],
                    "target_cap_hit_fraction": target_parts["cap_hit_fraction"],
                    "source_residual_radius_component": source_parts["residual_radius_component"],
                    "target_residual_radius_component": target_parts["residual_radius_component"],
                    "source_log_radius_component": source_parts["log_radius_component"],
                    "target_log_radius_component": target_parts["log_radius_component"],
                    "source_eb_radius": result["source_hilbert_eb_radius"],
                    "target_eb_radius": result["target_hilbert_eb_radius"],
                    "source_exact_center_shift": result["source_exact_weighted_center_shift"],
                    "target_exact_center_shift": result["target_exact_weighted_center_shift"],
                    "empirical_mmd": result["full_parent_empirical_mmd"],
                    "population_mmd_upper": result["population_mmd_upper"],
                    "wall_seconds": elapsed,
                    "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "status": "ENGINEERING_SAMPLE_SIZE_SENSITIVITY_NOT_COVERAGE_EVIDENCE",
                }
            )

    # Multi-seed asymmetric severe-domain sweep. Each seed gets an
    # independently generated parent pair; source prefixes remain nested
    # within that seed to isolate sample-size effects without cross-seed reuse.
    source_size_grid = (512, 700, 1024, 1536)
    target_size = 2816
    imbalance_seed_offsets = tuple(index * 1_000_003 for index in range(5))
    imbalance_records = []
    for seed_index, seed_offset in enumerate(imbalance_seed_offsets):
        imbalance_config = dict(SCENARIOS["severe_small_source"])
        imbalance_config["n_source"] = max(source_size_grid)
        imbalance_config["n_target"] = target_size
        imbalance_seed = seed + 88_000_000 + seed_offset
        imbalance_source, imbalance_target, _, _ = draw_replicate(
            imbalance_seed, imbalance_config, 1.0
        )
        imbalance_ktt = rbf_gram(imbalance_target, bandwidth=1.0)
        target_feature_sha256 = _array_sha256(imbalance_target)
        target_gram_sha256 = _array_sha256(imbalance_ktt)
        for n_source in source_size_grid:
            source_prefix = imbalance_source[:n_source]
            kss = rbf_gram(source_prefix, bandwidth=1.0)
            kst = rbf_gram(source_prefix, imbalance_target, bandwidth=1.0)
            source_feature_sha256 = _array_sha256(source_prefix)
            source_gram_sha256 = _array_sha256(kss)
            cross_gram_sha256 = _array_sha256(kst)
            for c2 in (0.125, 0.25, 0.5):
                started = time.perf_counter()
                result = full_parent_hilbert_eb_population_mmd_from_grams(
                    kss, imbalance_ktt, kst, ALPHA_MMD, bound=1.0, c1=0.5, c2=c2
                )
                elapsed = time.perf_counter() - started
                source_parts = _eb_radius_components(
                    result["source"], 1.0, ALPHA_MMD / 2.0, 0.5
                )
                target_parts = _eb_radius_components(
                    result["target"], 1.0, ALPHA_MMD / 2.0, 0.5
                )
                imbalance_records.append(
                    {
                        "scenario": "severe_imbalanced_nested_source_prefix",
                        "seed_index": seed_index,
                        "parent_seed": imbalance_seed,
                        "n_source": n_source,
                        "n_target": target_size,
                        "source_feature_sha256": source_feature_sha256,
                        "target_feature_sha256": target_feature_sha256,
                        "source_gram_sha256": source_gram_sha256,
                        "target_gram_sha256": target_gram_sha256,
                        "cross_gram_sha256": cross_gram_sha256,
                        "c1": 0.5,
                        "c2": c2,
                        "raw_lambda_first_source": source_parts["raw_lambda_first"],
                        "raw_lambda_first_target": target_parts["raw_lambda_first"],
                        "raw_lambda_quantiles_source": source_parts["raw_lambda_quantiles"],
                        "raw_lambda_quantiles_target": target_parts["raw_lambda_quantiles"],
                        "raw_lambda_max_source": source_parts["raw_lambda_max"],
                        "raw_lambda_max_target": target_parts["raw_lambda_max"],
                        "residual_sq_quantiles_source": source_parts["residual_sq_quantiles"],
                        "residual_sq_quantiles_target": target_parts["residual_sq_quantiles"],
                        "residual_sq_max_source": source_parts["residual_sq_max"],
                        "residual_sq_max_target": target_parts["residual_sq_max"],
                        "source_cap_hit_fraction": source_parts["cap_hit_fraction"],
                        "target_cap_hit_fraction": target_parts["cap_hit_fraction"],
                        "source_cap_hit_run_count": source_parts["cap_hit_run_count"],
                        "target_cap_hit_run_count": target_parts["cap_hit_run_count"],
                        "source_max_cap_hit_run": source_parts["max_cap_hit_run"],
                        "target_max_cap_hit_run": target_parts["max_cap_hit_run"],
                        "source_residual_radius_component": source_parts["residual_radius_component"],
                        "target_residual_radius_component": target_parts["residual_radius_component"],
                        "source_log_radius_component": source_parts["log_radius_component"],
                        "target_log_radius_component": target_parts["log_radius_component"],
                        "source_eb_radius": result["source_hilbert_eb_radius"],
                        "target_eb_radius": result["target_hilbert_eb_radius"],
                        "source_exact_center_shift": result["source_exact_weighted_center_shift"],
                        "target_exact_center_shift": result["target_exact_weighted_center_shift"],
                        "empirical_mmd": result["full_parent_empirical_mmd"],
                        "population_mmd_upper": result["population_mmd_upper"],
                        "wall_seconds": elapsed,
                        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                        "status": "ENGINEERING_MULTI_SEED_IMBALANCE_SENSITIVITY_NOT_COVERAGE_EVIDENCE",
                    }
                )


    return {
        "status": "ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE",
        "numerical_environment": _numerical_environment(),
        "seed": seed,
        "subsample_per_domain": subsample,
        "alpha_mmd": ALPHA_MMD,
        "c1_grid": list(c1_grid),
        "c2_grid_at_c1_0_5": [0.125, 0.25, 0.5],
        "sample_size_grid": list(size_grid),
        "sample_size_records": sample_size_records,
        "asymmetric_source_size_grid": list(source_size_grid),
        "asymmetric_target_size": target_size,
        "asymmetric_records": imbalance_records,
        "asymmetric_seed_offsets": list(imbalance_seed_offsets),
        "method": "FULL_PARENT_HILBERT_EB_VS_NESTED_MARTINGALE_WITH_C1_C2_AND_PARENT_SIZE_SENSITIVITY",
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--subsample", type=int, default=512)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/ct_exp018/finite_parent_mmd_smoke.json"),
    )
    args = parser.parse_args()
    result = run_smoke(args.seed, args.subsample)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "records": len(result["records"]), "sample_size_records": len(result["sample_size_records"]), "asymmetric_records": len(result["asymmetric_records"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
