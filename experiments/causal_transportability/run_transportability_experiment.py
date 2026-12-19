"""ADGI first controlled causal-transportability experiment.

Synthetic SCM benchmark. This is a research experiment, not production code.
Requires numpy; see the experiment-local requirements.txt.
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


def _sample_binary(rng: np.random.Generator, n: int, p: float) -> np.ndarray:
    return rng.binomial(1, p, size=n).astype(int)


def _randomized_sample(rng: np.random.Generator, n: int, p_x: float,
                       tau0: float, tau1: float, *, hidden_u: bool = False,
                       p_u: float = 0.5) -> dict[str, np.ndarray]:
    x = _sample_binary(rng, n, p_x)
    u = _sample_binary(rng, n, p_u) if hidden_u else np.zeros(n, dtype=int)
    a = _sample_binary(rng, n, 0.5)
    tau = tau0 + (tau1 - tau0) * (u if hidden_u else x)
    y = 1.0 + 0.2 * x + 0.15 * u + a * tau + rng.normal(0.0, 1.0, n)
    return {"x": x, "u": u, "a": a, "y": y}


def _stratum_effect(data: dict[str, np.ndarray], x_value: int) -> tuple[float, float]:
    mask = data["x"] == x_value
    treated = data["a"][mask] == 1
    control = ~treated
    yt, yc = data["y"][mask][treated], data["y"][mask][control]
    if len(yt) < 2 or len(yc) < 2:
        raise ValueError(f"insufficient treatment/control observations in X={x_value}")
    effect = float(yt.mean() - yc.mean())
    variance = float(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    return effect, variance


def transport_estimate(source: dict[str, np.ndarray], target_x: np.ndarray) -> dict[str, Any]:
    """Standardize source randomized conditional effects over target P(X)."""
    source_support = set(np.unique(source["x"]).tolist())
    target_support = set(np.unique(target_x).tolist())
    unsupported = sorted(target_support - source_support)
    if unsupported:
        return {"status": "UNIDENTIFIED_SUPPORT_VIOLATION",
                "unsupported_target_x": unsupported, "estimate": None, "ci95": None}
    tau, var = {}, {}
    for x_value in sorted(target_support):
        tau[x_value], var[x_value] = _stratum_effect(source, x_value)
    p1 = float(np.mean(target_x == 1))
    p0 = 1.0 - p1
    if target_support == {0}:
        estimate, variance = tau[0], var[0]
    elif target_support == {1}:
        estimate, variance = tau[1], var[1]
    else:
        estimate = p0 * tau[0] + p1 * tau[1]
        variance = p0**2 * var[0] + p1**2 * var[1]
        variance += (tau[1] - tau[0])**2 * p1 * p0 / len(target_x)
    se = float(np.sqrt(max(variance, 0.0)))
    return {"status": "POINT_ESTIMATED_UNDER_CONDITIONAL_EFFECT_INVARIANCE",
            "estimate": float(estimate), "se": se,
            "ci95": [float(estimate - 1.96 * se), float(estimate + 1.96 * se)],
            "source_stratum_effects": {str(k): float(v) for k, v in tau.items()},
            "target_p_x1": p1}


def _run_replicate(seed: int, n_source: int, n_target: int, scenario: str) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    if scenario == "observed_effect_modifier":
        source = _randomized_sample(rng, n_source, 0.2, 0.10, 0.40)
        target_x = _sample_binary(rng, n_target, 0.8)
        target_oracle_data = _randomized_sample(rng, n_target, 0.8, 0.10, 0.40)
        truth = 0.10 * 0.2 + 0.40 * 0.8
        naive = float(source["y"][source["a"] == 1].mean() - source["y"][source["a"] == 0].mean())
        estimate = transport_estimate(source, target_x)
        oracle = float(target_oracle_data["y"][target_oracle_data["a"] == 1].mean()
                       - target_oracle_data["y"][target_oracle_data["a"] == 0].mean())
        return {"seed": seed, "scenario": scenario, "truth": truth,
                "source_naive_ate": naive, "transport": estimate,
                "target_randomized_oracle": oracle}
    if scenario == "hidden_effect_modifier":
        source = _randomized_sample(rng, n_source, 0.5, 0.10, 0.50, hidden_u=True, p_u=0.2)
        target_x = _sample_binary(rng, n_target, 0.5)
        target_oracle_data = _randomized_sample(rng, n_target, 0.5, 0.10, 0.50, hidden_u=True, p_u=0.8)
        truth = 0.10 * 0.2 + 0.50 * 0.8
        naive = float(source["y"][source["a"] == 1].mean() - source["y"][source["a"] == 0].mean())
        estimate = transport_estimate(source, target_x)
        oracle = float(target_oracle_data["y"][target_oracle_data["a"] == 1].mean()
                       - target_oracle_data["y"][target_oracle_data["a"] == 0].mean())
        sensitivity = [0.10 * (1 - p) + 0.50 * p for p in (0.2, 0.8)]
        return {"seed": seed, "scenario": scenario, "truth": truth,
                "source_naive_ate": naive, "transport": estimate,
                "target_randomized_oracle": oracle,
                "sensitivity_interval_if_target_p_u_in_0_2_0_8": [min(sensitivity), max(sensitivity)],
                "warning": "Observed data cannot identify hidden U prevalence shift; point transport relies on an untestable assumption."}
    if scenario == "positivity_violation":
        source = _randomized_sample(rng, n_source, 0.0, 0.10, 0.40)
        target_x = _sample_binary(rng, n_target, 0.4)
        estimate = transport_estimate(source, target_x)
        return {"seed": seed, "scenario": scenario, "truth": 0.10 * 0.6 + 0.40 * 0.4,
                "transport": estimate,
                "expected_behavior": "Reject point transport because target X=1 has no source support."}
    raise ValueError(f"unknown scenario: {scenario}")


def run_experiment(replicates: int = 200, n_source: int = 6000,
                   n_target: int = 6000, seed: int = 20261221,
                   code_commit: str = "UNBOUND_LOCAL_WORKTREE") -> dict[str, Any]:
    if replicates < 1 or n_source < 100 or n_target < 100:
        raise ValueError("replicates must be >=1 and sample sizes >=100")
    scenarios = ["observed_effect_modifier", "hidden_effect_modifier", "positivity_violation"]
    all_rows = {name: [_run_replicate(seed + i, n_source, n_target, name)
                       for i in range(replicates)] for name in scenarios}
    summaries = {}
    for name, rows in all_rows.items():
        if name == "positivity_violation":
            rejected = sum(r["transport"]["status"] == "UNIDENTIFIED_SUPPORT_VIOLATION" for r in rows)
            summaries[name] = {"replicates": replicates, "support_rejections": rejected,
                               "support_rejection_rate": rejected / replicates}
            continue
        truth = rows[0]["truth"]
        estimates = np.array([r["transport"]["estimate"] for r in rows], dtype=float)
        naive = np.array([r["source_naive_ate"] for r in rows], dtype=float)
        oracle = np.array([r["target_randomized_oracle"] for r in rows], dtype=float)
        covered = np.array([r["transport"]["ci95"][0] <= truth <= r["transport"]["ci95"][1]
                            for r in rows], dtype=bool)
        summaries[name] = {
            "replicates": replicates, "truth": truth,
            "transport_mean": float(estimates.mean()), "transport_bias": float((estimates - truth).mean()),
            "transport_rmse": float(np.sqrt(np.mean((estimates - truth) ** 2))),
            "transport_ci95_coverage": float(covered.mean()),
            "naive_source_ate_mean": float(naive.mean()),
            "naive_source_ate_bias": float((naive - truth).mean()),
            "target_randomized_oracle_mean": float(oracle.mean()),
            "target_oracle_bias": float((oracle - truth).mean()),
        }
    source_path = Path(__file__).resolve()
    source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    return {"experiment": "ADGI-CT-EXP-001", "title": "Known-truth causal transportability synthetic benchmark",
            "code_commit": code_commit, "source_sha256": source_digest,
            "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
            "seed": seed, "replicates": replicates, "n_source": n_source, "n_target": n_target,
            "scenarios": summaries, "replicate_records": all_rows,
            "limitations": ["Synthetic SCM only; no empirical external validity claim.",
                            "Point transport assumes conditional effect invariance given observed X.",
                            "Hidden effect modification is not testable from observed X-only data.",
                            "Simple binary covariate and randomized source/target designs; no confounding, censoring or measurement error."]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--n-source", type=int, default=6000)
    parser.add_argument("--n-target", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--code-commit", required=True, help="40-character Git commit SHA of frozen experiment code")
    parser.add_argument("--output", type=Path, default=Path("artifacts/causal_transportability/ct_exp_001_results.json"))
    args = parser.parse_args()
    if len(args.code_commit) != 40 or any(ch not in "0123456789abcdef" for ch in args.code_commit.lower()):
        parser.error("--code-commit must be a 40-character hexadecimal Git SHA")
    result = run_experiment(args.replicates, args.n_source, args.n_target, args.seed, args.code_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": result["experiment"], "scenarios": result["scenarios"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
