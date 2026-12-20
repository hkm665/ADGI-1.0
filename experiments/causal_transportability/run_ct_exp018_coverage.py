"""Dedicated CT-EXP-018 paired coverage runner.

Smoke mode is engineering-only. Formal mode is frozen at 5,000 replicates/cell.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import t as student_t

from experiments.causal_transportability.analytic_truth_audit import audit_against_frozen_dgp
from experiments.causal_transportability.run_hilbert_eb_pilot import run_pilot

ROOT_SEED = 20261220
FORMAL_REPLICATES_PER_CELL = 5000
EXPECTED_CELLS = (
    "moderate|ell=1",
    "moderate|ell=2",
    "severe|ell=1",
    "severe|ell=2",
    "severe_small_source|ell=1",
    "severe_small_source|ell=2",
)
FAMILY_ALPHA = 0.05
COVERAGE_TOLERANCE = 0.01
SOURCE_FILES = (
    "experiments/causal_transportability/run_ct_exp018_coverage.py",
    "experiments/causal_transportability/analytic_truth_audit.py",
    "experiments/causal_transportability/run_hilbert_eb_pilot.py",
    "experiments/causal_transportability/hilbert_empirical_bernstein.py",
    "experiments/causal_transportability/run_mmd_exp010.py",
    "experiments/causal_transportability/validate_ct_exp018_coverage_artifacts.py",
    "experiments/causal_transportability/validate_ct_exp018_failure_artifacts.py",
    "docs/research/causal-transportability-ct-exp018-preregistered-coverage-study-v1.md",
)


def clopper_pearson_lower(successes: int, trials: int, alpha: float) -> float:
    """Exact one-sided (1-alpha) Clopper-Pearson lower confidence limit."""
    if trials <= 0 or not 0 <= successes <= trials or not 0 < alpha < 1:
        raise ValueError("invalid binomial confidence inputs")
    if successes == 0:
        return 0.0
    return float(beta_dist.ppf(alpha, successes, trials - successes + 1))


def paired_width_summary(differences: list[float], family_alpha: float) -> dict:
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("paired width differences must contain >=2 finite values")
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    critical = float(student_t.ppf(1.0 - family_alpha / 2.0, n - 1))
    half = critical * sd / np.sqrt(n)
    return {
        "n": n,
        "mean_candidate_minus_mcdiarmid": mean,
        "sample_sd": sd,
        "bonferroni_familywise_95_ci": [mean - half, mean + half],
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p90": float(np.quantile(values, 0.90)),
    }


def coverage_summary(records: list[dict], key: str, nominal: float) -> dict:
    n = len(records)
    successes = sum(bool(row[key]) for row in records)
    lower = clopper_pearson_lower(successes, n, FAMILY_ALPHA / len(EXPECTED_CELLS))
    return {
        "successes": successes,
        "trials": n,
        "estimate": successes / n,
        "exact_one_sided_cp_lower_bonferroni": lower,
        "acceptance_floor": nominal - COVERAGE_TOLERANCE,
        "passes_cell_gate": lower >= nominal - COVERAGE_TOLERANCE,
    }


def run_study(replicates: int, seed: int, subsample: int, formal: bool, *, on_record=None, progress=None) -> tuple[dict, list[dict]]:
    if formal and (replicates != FORMAL_REPLICATES_PER_CELL or seed != ROOT_SEED or subsample != 512):
        raise ValueError("formal run must use exactly 5000/cell, seed 20261220, and subsample 512")
    if replicates < 5 or subsample < 64:
        raise ValueError("runner requires >=5 replicates and subsample >=64")

    if progress is not None:
        progress.clear()
        progress.update({"phase": "preflight", "cell": None, "replicate": None, "data_seed": None})
    audit_against_frozen_dgp()
    if progress is not None:
        progress.clear()
        progress.update({"phase": "replicate", "cell": None, "replicate": None, "data_seed": None})
    pilot = run_pilot(replicates=replicates, seed=seed, subsample=subsample, on_record=on_record, progress=progress)
    if progress is not None:
        progress.clear()
        progress.update({"phase": "runner_summary", "cell": None, "replicate": None, "data_seed": None})
    rows: list[dict] = []
    summaries: dict[str, dict] = {}
    for cell in EXPECTED_CELLS:
        if cell not in pilot["results"]:
            raise RuntimeError(f"missing preregistered cell: {cell}")
        group = pilot["results"][cell]
        cell_rows = []
        for record in group["records"]:
            row = {
                "cell": cell,
                "replicate": int(record["replicate"]),
                "data_seed": int(record["data_seed"]),
                "source_ate_truth": float(record["source_ate_truth"]),
                "target_ate_truth": float(record["target_ate_truth"]),
                "source_ate_estimate": float(record["source_ate_estimate"]),
                "source_ate_low": float(record["source_ate_low"]),
                "source_ate_high": float(record["source_ate_high"]),
                "source_ate_radius": float(record["source_ate_radius"]),
                "old_target_low": float(record["old_target_low"]),
                "old_target_high": float(record["old_target_high"]),
                "candidate_target_low": float(record["candidate_target_low"]),
                "candidate_target_high": float(record["candidate_target_high"]),
                "population_mmd": float(record["population_mmd"]),
                "mcdiarmid_mmd_upper": float(record["old_mmd_upper"]),
                "candidate_mmd_upper": float(record["candidate_mmd_upper"]),
                "mcdiarmid_mmd_covers": bool(record["old_mmd_covers"]),
                "candidate_mmd_covers": bool(record["candidate_mmd_covers"]),
                "mcdiarmid_target_covers": bool(record["old_target_covers"]),
                "candidate_target_covers": bool(record["candidate_target_covers"]),
                "mcdiarmid_target_width": float(record["old_target_width"]),
                "candidate_target_width": float(record["candidate_target_width"]),
                "paired_width_difference": float(
                    record["candidate_target_width"] - record["old_target_width"]
                ),
                "weighted_empirical_mmd": float(record["weighted_empirical_mmd"]),
                "candidate_source_radius": float(record["candidate_source_radius"]),
                "candidate_target_radius": float(record["candidate_target_radius"]),
            }
            numeric = [v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if not all(np.isfinite(numeric)):
                raise ArithmeticError(f"non-finite output at {cell} replicate {row['replicate']}")
            cell_rows.append(row)
        ids = [row["replicate"] for row in cell_rows]
        if ids != list(range(replicates)):
            raise RuntimeError(f"replicate IDs are incomplete or out of order in {cell}")
        rows.extend(cell_rows)

        mmd = coverage_summary(cell_rows, "candidate_mmd_covers", 0.975)
        ate = coverage_summary(cell_rows, "candidate_target_covers", 0.950)
        old_mmd = coverage_summary(cell_rows, "mcdiarmid_mmd_covers", 0.975)
        old_ate = coverage_summary(cell_rows, "mcdiarmid_target_covers", 0.950)
        width = paired_width_summary(
            [row["paired_width_difference"] for row in cell_rows],
            FAMILY_ALPHA / len(EXPECTED_CELLS),
        )
        summaries[cell] = {
            "replicates": len(cell_rows),
            "candidate_mmd_coverage": mmd,
            "candidate_target_ate_coverage": ate,
            "mcdiarmid_mmd_coverage": old_mmd,
            "mcdiarmid_target_ate_coverage": old_ate,
            "paired_width": width,
        }

    expected_total = replicates * len(EXPECTED_CELLS)
    if len(rows) != expected_total or len({(r["cell"], r["replicate"]) for r in rows}) != expected_total:
        raise RuntimeError("global row count or (cell, replicate) uniqueness check failed")

    all_candidate_gates = all(
        summaries[cell]["candidate_mmd_coverage"]["passes_cell_gate"]
        and summaries[cell]["candidate_target_ate_coverage"]["passes_cell_gate"]
        for cell in EXPECTED_CELLS
    )
    summary = {
        "experiment": "CT-EXP-018-PREREGISTERED-PAIRED-COVERAGE",
        "status": "FORMAL_RESULT_PENDING_INDEPENDENT_VALIDATION" if formal else "ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE",
        "formal": formal,
        "root_seed": seed,
        "replicates_per_cell": replicates,
        "subsample_per_domain": subsample,
        "expected_cells": list(EXPECTED_CELLS),
        "raw_row_count": len(rows),
        "family_alpha": FAMILY_ALPHA,
        "bonferroni_per_cell_one_sided_alpha": FAMILY_ALPHA / len(EXPECTED_CELLS),
        "candidate_all_cell_coverage_gate_passes": all_candidate_gates if formal else None,
        "results": summaries,
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        "git_commit": __import__("os").environ.get("GITHUB_SHA"),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parents[2] / name).read_bytes()).hexdigest()
            for name in SOURCE_FILES
        },
        "limitations": [
            "Synthetic DGP only; exact conditional-effect invariance is planted by construction.",
            "Coverage of MMD does not establish causal effect invariance, overlap, or identification.",
            "Smoke runs are not coverage evidence and cannot pass the formal gate.",
            "Candidate remains NOT ADOPTED pending independent validation and separate review.",
        ],
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--seed", type=int, default=ROOT_SEED)
    parser.add_argument("--subsample", type=int, default=512)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.rows.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.rows.with_name("partial_rows.jsonl")
    failures_path = args.rows.with_name("failures.json")
    # Never allow a prior invocation's complete outputs to masquerade as
    # artifacts from this invocation if the new run fails or is interrupted.
    for stale_path in (args.summary, args.rows, partial_path, failures_path):
        if stale_path.exists():
            stale_path.unlink()
    progress = {}

    def checkpoint(cell, record):
        payload = {"cell": cell, **record}
        with partial_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, allow_nan=False, sort_keys=True) + "\n")

    try:
        summary, rows = run_study(
            args.replicates, args.seed, args.subsample, args.formal,
            on_record=checkpoint, progress=progress,
        )
    except Exception as exc:
        if partial_path.exists():
            with partial_path.open(encoding="utf-8") as partial_handle:
                partial_count = sum(1 for line in partial_handle if line.strip())
        else:
            partial_count = 0
        failure = {
            "status": "FAILED_STOPPED_NO_COVERAGE_DECISION",
            "failure_count": 1,
            "failure": {
                "phase": progress.get("phase", "preflight"),
                "cell": progress.get("cell"),
                "replicate": progress.get("replicate"),
                "data_seed": progress.get("data_seed"),
                "exception_type": type(exc).__name__,
                "message": str(exc),
            },
            "partial_row_count": partial_count,
            "formal": args.formal,
            "root_seed": args.seed,
            "replicates_per_cell_requested": args.replicates,
            "subsample_per_domain": args.subsample,
        }
        failures_path.write_text(json.dumps(failure, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        failed_summary = {
            "experiment": "CT-EXP-018-PREREGISTERED-PAIRED-COVERAGE",
            "status": "FAILED_INCOMPLETE_NO_COVERAGE_DECISION",
            "formal": args.formal,
            "root_seed": args.seed,
            "replicates_per_cell": args.replicates,
            "subsample_per_domain": args.subsample,
            "raw_row_count": partial_count,
            "results": {},
            "candidate_all_cell_coverage_gate_passes": None,
            "failure_artifact": failures_path.name,
            "partial_rows_artifact": partial_path.name,
        }
        args.summary.write_text(json.dumps(failed_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        raise SystemExit(1) from exc

    if partial_path.exists():
        partial_path.unlink()
    if failures_path.exists():
        failures_path.unlink()
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with args.rows.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    print(json.dumps({"status": summary["status"], "raw_row_count": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
