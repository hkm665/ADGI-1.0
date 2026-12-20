"""ADGI CT-EXP-010: density-ratio-free MMD/RKHS transport intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

BETA = 0.20
ALPHA_SOURCE = 0.025
ALPHA_MMD = 0.025
MMD_SUBSAMPLE = 512
SCENARIOS = {
    "moderate": {
        "target_cov": "moderate",
        "n_source": 2400,
        "n_target": 2400,
    },
    "severe": {
        "target_cov": "severe",
        "n_source": 2400,
        "n_target": 2400,
    },
    "severe_small_source": {
        "target_cov": "severe",
        "n_source": 700,
        "n_target": 2400,
    },
}


def covariance(kind: str) -> np.ndarray:
    if kind == "source":
        matrix = np.full((4, 4), 0.35)
        np.fill_diagonal(matrix, 1.0)
    elif kind == "moderate":
        matrix = np.full((4, 4), 0.45)
        np.fill_diagonal(matrix, [1.2, 0.9, 1.1, 0.8])
    elif kind == "severe":
        matrix = np.full((4, 4), 0.30)
        np.fill_diagonal(matrix, [1.8, 0.65, 1.5, 0.7])
    else:
        raise ValueError(f"unknown covariance kind: {kind}")
    if np.min(np.linalg.eigvalsh(matrix)) <= 0:
        raise ValueError(f"{kind} covariance is not positive definite")
    return matrix


def tau(x: np.ndarray, ell: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return BETA * np.exp(-np.sum(x * x, axis=1) / (2.0 * ell * ell))


def gaussian_ate(cov: np.ndarray, ell: float) -> float:
    return float(BETA / np.sqrt(np.linalg.det(np.eye(cov.shape[0]) + cov / (ell * ell))))


def gaussian_rbf_mmd(source_cov: np.ndarray, target_cov: np.ndarray, ell: float) -> float:
    d = source_cov.shape[0]
    eye = np.eye(d)
    a = np.linalg.det(eye + 2.0 * target_cov / (ell * ell)) ** -0.5
    b = np.linalg.det(eye + 2.0 * source_cov / (ell * ell)) ** -0.5
    c = np.linalg.det(eye + (source_cov + target_cov) / (ell * ell)) ** -0.5
    value = a + b - 2.0 * c
    if value < -1e-10:
        raise ArithmeticError(f"negative squared population MMD: {value}")
    return float(np.sqrt(max(0.0, value)))


def empirical_rbf_mmd(x_source: np.ndarray, x_target: np.ndarray, ell: float, block: int = 128) -> float:
    """Biased V-statistic MMD, evaluated in blocks to bound peak memory."""
    xs = np.asarray(x_source, dtype=float)
    xt = np.asarray(x_target, dtype=float)
    if xs.ndim != 2 or xt.ndim != 2 or xs.shape[1] != xt.shape[1]:
        raise ValueError("source and target arrays must be 2-D with equal feature dimensions")
    if len(xs) == 0 or len(xt) == 0 or ell <= 0:
        raise ValueError("nonempty samples and positive bandwidth required")

    def kernel_sum(a: np.ndarray, b: np.ndarray) -> float:
        total = 0.0
        b_norm = np.sum(b * b, axis=1)[None, :]
        for start in range(0, len(a), block):
            aa = a[start : start + block]
            dist2 = np.maximum(
                np.sum(aa * aa, axis=1)[:, None] + b_norm - 2.0 * aa @ b.T,
                0.0,
            )
            total += float(np.exp(-dist2 / (2.0 * ell * ell)).sum())
        return total

    ss = kernel_sum(xs, xs) / (len(xs) * len(xs))
    tt = kernel_sum(xt, xt) / (len(xt) * len(xt))
    st = kernel_sum(xs, xt) / (len(xs) * len(xt))
    squared = ss + tt - 2.0 * st
    if squared < -1e-9:
        raise ArithmeticError(f"negative empirical squared MMD: {squared}")
    return float(np.sqrt(max(0.0, squared)))


def mmd_upper_bound(d_hat: float, n_source: int, n_target: int, alpha: float = ALPHA_MMD,
                    kappa: float = 1.0) -> float:
    """McDiarmid bound for bounded-kernel empirical mean embeddings."""
    if not (0.0 < alpha < 1.0) or n_source < 1 or n_target < 1 or kappa <= 0:
        raise ValueError("invalid MMD confidence inputs")
    log_term = np.sqrt(2.0 * np.log(2.0 / alpha))
    correction = kappa * (
        1.0 / np.sqrt(n_source) + log_term / np.sqrt(n_source)
        + 1.0 / np.sqrt(n_target) + log_term / np.sqrt(n_target)
    )
    return float(d_hat + correction)


def source_ate_interval(y: np.ndarray, treatment: np.ndarray, alpha: float = ALPHA_SOURCE):
    y = np.asarray(y, dtype=float)
    raw_treatment = np.asarray(treatment)
    try:
        alpha = float(alpha)
    except (TypeError, ValueError):
        raise ValueError("alpha must be a finite scalar in (0, 1)") from None
    if y.ndim != 1 or raw_treatment.ndim != 1 or raw_treatment.shape != y.shape:
        raise ValueError("outcomes and treatment must be aligned one-dimensional arrays")
    if not np.all(np.isfinite(y)):
        raise ValueError("outcomes must contain only finite values")
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be a finite scalar in (0, 1)")
    if not np.all(np.isin(raw_treatment, (0, 1))):
        raise ValueError("treatment labels must be exactly binary 0/1 values")
    a = raw_treatment.astype(int, copy=False)
    y1, y0 = y[a == 1], y[a == 0]
    if len(y1) == 0 or len(y0) == 0:
        raise ValueError("both randomized treatment arms must be represented")
    estimate = float(np.mean(y1) - np.mean(y0))
    # tau(X) is in [0, BETA]. Hoeffding's lemma gives variance proxy
    # BETA^2/4 for its centered contribution; Gaussian noise adds variance 1.
    proxy = (1.0 + BETA * BETA / 4.0) / len(y1) + 1.0 / len(y0)
    radius = float(np.sqrt(2.0 * proxy * np.log(2.0 / alpha)))
    return estimate, estimate - radius, estimate + radius, radius


def target_interval(source_low: float, source_high: float, d_upper: float,
                    effect_norm_bound: float = BETA, drift_bound: float | None = None):
    try:
        source_low, source_high = float(source_low), float(source_high)
        d_upper, effect_norm_bound = float(d_upper), float(effect_norm_bound)
        drift_bound = None if drift_bound is None else float(drift_bound)
    except (TypeError, ValueError):
        raise ValueError("interval endpoints and bounds must be numeric scalars") from None
    if not np.isfinite(source_low) or not np.isfinite(source_high) or source_low > source_high:
        raise ValueError("source interval endpoints must be finite and ordered")
    if not np.isfinite(d_upper) or d_upper < 0:
        raise ValueError("MMD upper bound must be finite and nonnegative")
    if not np.isfinite(effect_norm_bound) or effect_norm_bound < 0:
        raise ValueError("effect norm bound must be finite and nonnegative")
    if drift_bound is not None and (not np.isfinite(drift_bound) or drift_bound < 0):
        raise ValueError("drift bound must be finite and nonnegative")
    # No supplied drift bound means the target effect shift is unrestricted.
    # Returning the whole real line is conservative and prevents an omitted
    # invariance premise from silently becoming a zero-drift certificate.
    if drift_bound is None:
        return float("-inf"), float("inf")
    expansion = effect_norm_bound * d_upper + drift_bound
    if not np.isfinite(expansion):
        raise ValueError("target interval expansion must be finite")
    return float(source_low - expansion), float(source_high + expansion)


def certification_gate(*, source_identified: bool, rkhs_norm_certified: bool,
                        conditional_effect_invariant: bool, drift_bound: float | None):
    """Fail closed unless source identification, RKHS norm, and effect transport hold."""
    if not all(isinstance(value, (bool, np.bool_)) for value in
               (source_identified, rkhs_norm_certified, conditional_effect_invariant)):
        raise ValueError("certification premise flags must be booleans")
    try:
        drift_bound = None if drift_bound is None else float(drift_bound)
    except (TypeError, ValueError):
        raise ValueError("drift bound must be None or a finite nonnegative scalar") from None
    reasons = []
    if not source_identified:
        reasons.append("SOURCE_ATE_NOT_IDENTIFIED")
    if not rkhs_norm_certified:
        reasons.append("RKHS_EFFECT_NORM_UNCERTIFIED")
    if not conditional_effect_invariant and drift_bound is None:
        reasons.append("TARGET_EFFECT_DRIFT_UNBOUNDED")
    if drift_bound is not None and (not np.isfinite(drift_bound) or drift_bound < 0):
        reasons.append("INVALID_DRIFT_BOUND")
    return {"certified": not reasons, "reasons": reasons}


def draw_replicate(seed: int, cfg: dict, ell: float):
    rng = np.random.default_rng(seed)
    xs = rng.multivariate_normal(np.zeros(4), covariance("source"), cfg["n_source"])
    xt = rng.multivariate_normal(np.zeros(4), covariance(cfg["target_cov"]), cfg["n_target"])

    # Fixed 1:1 allocation, randomized over source units.
    n1 = cfg["n_source"] // 2
    treatment = np.zeros(cfg["n_source"], dtype=int)
    treatment[:n1] = 1
    treatment = treatment[rng.permutation(cfg["n_source"])]
    observed = np.where(
        treatment == 1,
        tau(xs, ell) + rng.normal(0.0, 1.0, cfg["n_source"]),
        rng.normal(0.0, 1.0, cfg["n_source"]),
    )
    return xs, xt, treatment, observed


def run(replicates: int = 1000, seed: int = 20261231, mmd_subsample: int = MMD_SUBSAMPLE):
    if replicates < 1000:
        raise ValueError("formal EXP-010 requires at least 1000 outer replicates")
    if mmd_subsample < 64:
        raise ValueError("MMD subsample must be at least 64")
    source_cov = covariance("source")
    results = {}
    raw_rows = []

    for scenario_index, (scenario, cfg) in enumerate(SCENARIOS.items()):
        for ell in (1.0, 2.0):
            truth_s = gaussian_ate(source_cov, ell)
            truth_t = gaussian_ate(covariance(cfg["target_cov"]), ell)
            population_mmd = gaussian_rbf_mmd(source_cov, covariance(cfg["target_cov"]), ell)
            records = []
            for replicate in range(replicates):
                data_seed = seed + scenario_index * 1_000_000 + int(ell * 1000) * 10_000 + replicate
                xs, xt, treatment, observed = draw_replicate(data_seed, cfg, ell)
                rng = np.random.default_rng(data_seed + 91_337)
                ms = min(mmd_subsample, len(xs))
                mt = min(mmd_subsample, len(xt))
                si = rng.choice(len(xs), size=ms, replace=False)
                ti = rng.choice(len(xt), size=mt, replace=False)
                d_hat = empirical_rbf_mmd(xs[si], xt[ti], ell)
                d_upper = mmd_upper_bound(d_hat, ms, mt)
                source_est, source_low, source_high, source_radius = source_ate_interval(observed, treatment)
                low, high = target_interval(source_low, source_high, d_upper, BETA, drift_bound=0.0)
                row = {
                    "scenario": scenario,
                    "ell": ell,
                    "replicate": replicate,
                    "n_source": len(xs),
                    "n_target": len(xt),
                    "mmd_n_source": ms,
                    "mmd_n_target": mt,
                    "source_ate_truth": truth_s,
                    "target_ate_truth": truth_t,
                    "source_ate_estimate": source_est,
                    "source_ate_low": source_low,
                    "source_ate_high": source_high,
                    "source_ate_radius": source_radius,
                    "population_mmd": population_mmd,
                    "empirical_mmd": d_hat,
                    "mmd_upper": d_upper,
                    "target_ate_low": low,
                    "target_ate_high": high,
                    "target_ate_width": high - low,
                    "source_interval_covers": source_low <= truth_s <= source_high,
                    "target_interval_covers": low <= truth_t <= high,
                    "ratio_second_moment_finite": bool(
                        np.min(np.linalg.eigvalsh(2.0 * np.linalg.inv(covariance(cfg["target_cov"]))
                                                   - np.linalg.inv(source_cov))) > 0
                    ),
                }
                records.append(row)
                raw_rows.append(row)

            cover = np.asarray([r["target_interval_covers"] for r in records], dtype=float)
            source_cover = np.asarray([r["source_interval_covers"] for r in records], dtype=float)
            widths = np.asarray([r["target_ate_width"] for r in records], dtype=float)
            mmd_gap = np.asarray([r["mmd_upper"] - r["population_mmd"] for r in records], dtype=float)
            results[f"{scenario}|ell={ell:g}"] = {
                "n_source": cfg["n_source"],
                "n_target": cfg["n_target"],
                "mmd_subsample": mmd_subsample,
                "source_ate_truth": truth_s,
                "target_ate_truth": truth_t,
                "population_mmd": population_mmd,
                "ratio_second_moment_finite": records[0]["ratio_second_moment_finite"],
                "source_interval_coverage": float(source_cover.mean()),
                "target_interval_coverage": float(cover.mean()),
                "target_interval_mean_width": float(widths.mean()),
                "target_interval_median_width": float(np.median(widths)),
                "mmd_upper_bound_empirical_coverage": float(np.mean(mmd_gap >= -1e-12)),
                "mean_empirical_mmd": float(np.mean([r["empirical_mmd"] for r in records])),
                "mean_mmd_upper": float(np.mean([r["mmd_upper"] for r in records])),
                "replicates": replicates,
            }

    summary = {
        "experiment": "ADGI-CT-EXP-010",
        "seed": seed,
        "outer_replicates": replicates,
        "mmd_subsample_size": mmd_subsample,
        "alpha_source": ALPHA_SOURCE,
        "alpha_mmd": ALPHA_MMD,
        "combined_nominal_coverage_lower_bound": 1.0 - ALPHA_SOURCE - ALPHA_MMD,
        "kernel": "RBF exp(-||x-z||^2/(2*ell^2))",
        "effect": "tau(x)=0.20*exp(-||x||^2/(2*ell^2)); exact RKHS norm 0.20",
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": results,
        "limitations": [
            "Synthetic benchmark under exact conditional-effect invariance.",
            "MMD uses a prespecified random subsample; confidence correction uses the actual subsample sizes.",
            "The RKHS norm bound and causal invariance are design truths in the primary DGP, not empirically established facts.",
            "MMD is not a support-overlap or causal-identification certificate.",
            "Coverage is estimated over finite Monte Carlo replicates and is not itself a production guarantee.",
        ],
    }
    return summary, raw_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--mmd-subsample", type=int, default=MMD_SUBSAMPLE)
    parser.add_argument("--summary", type=Path, default=Path("artifacts/causal_transportability/ct_exp_010_summary.json"))
    parser.add_argument("--rows", type=Path, default=Path("artifacts/causal_transportability/ct_exp_010_rows.json"))
    args = parser.parse_args()
    summary, rows = run(args.replicates, args.seed, args.mmd_subsample)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.rows.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["results"], indent=2))


if __name__ == "__main__":
    main()
