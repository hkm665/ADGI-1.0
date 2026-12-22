"""Non-formal fixed-draw diagnostic for multivariate-normal factorization drift.

This diagnostic never changes the frozen CT-EXP-018/EXP-010 data generator.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import platform
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

from experiments.causal_transportability.canonical_svd_factor import canonical_factor_from_svd
from experiments.causal_transportability.run_mmd_exp010 import (
    covariance,
    empirical_rbf_mmd,
)


def array_sha256(values: np.ndarray) -> str:
    array = np.asarray(values, dtype="<f8", order="C")
    digest = hashlib.sha256()
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(bytes([0]))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def runtime_metadata() -> dict:
    build = io.StringIO()
    with contextlib.redirect_stdout(build):
        np.show_config()
    runtime = io.StringIO()
    with contextlib.redirect_stdout(runtime):
        np.show_runtime()
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "numpy_build_config": build.getvalue(),
        "numpy_runtime_config": runtime.getvalue(),
        "threadpool_runtime": threadpool_info(),
    }


def diagnose(seed: int = 20261220, n: int = 512, bandwidth: float = 1.0) -> dict:
    if n < 64 or not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("n must be >=64 and bandwidth must be finite and positive")
    kinds = ("source", "moderate", "severe")
    samples = {"svd": {}, "cholesky": {}, "numpy_default": {}, "canonical_svd": {}}
    details = {}
    for index, kind in enumerate(kinds):
        matrix = covariance(kind)
        draw_seed = seed + index * 100_003
        rng = np.random.default_rng(draw_seed)
        rng_initial_state = json.dumps(
            rng.bit_generator.state, sort_keys=True, separators=(",", ":")
        )
        z = rng.standard_normal((n, matrix.shape[0]))
        rng_post_draw_state = json.dumps(
            rng.bit_generator.state, sort_keys=True, separators=(",", ":")
        )
        u, singular_values, vh = np.linalg.svd(matrix)
        svd_factor = u * np.sqrt(singular_values)
        cholesky_factor = np.linalg.cholesky(matrix)
        svd_sample = z @ svd_factor.T
        cholesky_sample = z @ cholesky_factor.T
        canonical_factor, canonical_vectors, canonical_clusters = canonical_factor_from_svd(matrix)
        canonical_sample = z @ canonical_factor.T
        numpy_sample = np.random.default_rng(draw_seed).multivariate_normal(
            np.zeros(matrix.shape[0]), matrix, size=n
        )
        samples["svd"][kind] = svd_sample
        samples["cholesky"][kind] = cholesky_sample
        samples["numpy_default"][kind] = numpy_sample
        samples["canonical_svd"][kind] = canonical_sample
        details[kind] = {
            "covariance_sha256": array_sha256(matrix),
            "rng_bit_generator": type(rng.bit_generator).__name__,
            "rng_initial_state_sha256": hashlib.sha256(
                rng_initial_state.encode()
            ).hexdigest(),
            "rng_post_draw_state_sha256": hashlib.sha256(
                rng_post_draw_state.encode()
            ).hexdigest(),
            "standard_normal_sha256": array_sha256(z),
            "svd_u_sha256": array_sha256(u),
            "svd_singular_values_sha256": array_sha256(singular_values),
            "svd_vh_sha256": array_sha256(vh),
            "svd_factor_sha256": array_sha256(svd_factor),
            "cholesky_factor_sha256": array_sha256(cholesky_factor),
            "canonical_svd_factor_sha256": array_sha256(canonical_factor),
            "canonical_svd_sample_sha256": array_sha256(canonical_sample),
            "canonical_svd_sample": canonical_sample.tolist(),
            "canonical_svd_factor": canonical_factor.tolist(),
            "canonical_svd_basis": canonical_vectors.tolist(),
            "canonical_svd_clusters": canonical_clusters,
            "canonical_svd_reconstruction_frobenius": float(
                np.linalg.norm(canonical_factor @ canonical_factor.T - matrix, ord="fro")
            ),
            # Small 4x4 matrices are retained to compare basis orientation,
            # not merely hash equality, across controlled BLAS dispatch runs.
            "svd_u": u.tolist(),
            "svd_vh": vh.tolist(),
            "svd_factor": svd_factor.tolist(),
            "cholesky_factor": cholesky_factor.tolist(),
            "svd_sample_sha256": array_sha256(svd_sample),
            "cholesky_sample_sha256": array_sha256(cholesky_sample),
            "numpy_default_sample_sha256": array_sha256(numpy_sample),
            "numpy_default_matches_manual_svd": bool(
                np.allclose(numpy_sample, svd_sample, rtol=1e-12, atol=1e-12)
            ),
            "svd_reconstruction_frobenius": float(
                np.linalg.norm(svd_factor @ svd_factor.T - matrix, ord="fro")
            ),
            "cholesky_reconstruction_frobenius": float(
                np.linalg.norm(cholesky_factor @ cholesky_factor.T - matrix, ord="fro")
            ),
            "svd_orthogonality_frobenius": float(
                np.linalg.norm(u.T @ u - np.eye(matrix.shape[0]), ord="fro")
            ),
            "singular_values": singular_values.tolist(),
        }
    pairwise = {}
    for target in ("moderate", "severe"):
        for method in ("svd", "cholesky", "numpy_default", "canonical_svd"):
            pairwise[f"source_vs_{target}_{method}_empirical_mmd"] = empirical_rbf_mmd(
                samples[method]["source"], samples[method][target], bandwidth
            )
    return {
        "status": "NON_FORMAL_FIXED_DRAW_FACTOR_DIAGNOSTIC",
        "seed": seed,
        "n_per_covariance": n,
        "bandwidth": bandwidth,
        "numerical_environment": runtime_metadata(),
        "covariance_diagnostics": details,
        "pairwise_empirical_mmd": pairwise,
        "interpretation_boundary": (
            "One-host diagnostic only. Hash differences across methods do not establish "
            "cross-host root cause. Cholesky is diagnostic only and does not replace "
            "the frozen NumPy default-SVD sampler."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--bandwidth", type=float, default=1.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/ct_exp018/multivariate_normal_repro_diagnostic.json"),
    )
    args = parser.parse_args()
    result = diagnose(args.seed, args.n, args.bandwidth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + chr(10))
    print(json.dumps({
        "status": result["status"],
        "output": str(args.output),
        "all_numpy_default_match_manual_svd": all(
            item["numpy_default_matches_manual_svd"]
            for item in result["covariance_diagnostics"].values()
        ),
        "pairwise_empirical_mmd": result["pairwise_empirical_mmd"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
