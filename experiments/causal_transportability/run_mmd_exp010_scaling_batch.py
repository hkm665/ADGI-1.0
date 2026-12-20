"""Resumable, paired CT-EXP-017 MMD sample-size scaling simulation.

The frozen EXP-010 primary runner/artifact is never modified. Each batch owns a
disjoint global replicate interval and writes raw JSONL plus provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import shutil
import tempfile
from pathlib import Path

import numpy as np

FROZEN_SEED = 20261220

from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD, ALPHA_SOURCE, SCENARIOS, BETA, covariance, draw_replicate,
    empirical_rbf_mmd, gaussian_ate, gaussian_rbf_mmd, mmd_upper_bound,
    source_ate_interval, target_interval,
)
from experiments.causal_transportability.run_mmd_exp010_scaling import (
    nested_subsample_indices, scaling_caps,
)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n < 1 or successes < 0 or successes > n:
        raise ValueError("invalid binomial counts")
    p = successes / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    lower = 0.0 if successes == 0 else float(center - half)
    upper = 1.0 if successes == n else float(center + half)
    return lower, upper


def run_batch(batch_index: int, batch_size: int = 100, total_replicates: int = 1000,
              seed: int = FROZEN_SEED, output_dir: Path = Path("ct_exp017_batch"),
              overwrite: bool = False) -> dict:
    if batch_size < 1 or total_replicates < 1000 or batch_index < 0:
        raise ValueError("invalid batch configuration")
    start = batch_index * batch_size
    stop = min(start + batch_size, total_replicates)
    if start >= total_replicates:
        raise ValueError("batch index is outside the replicate range")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "rows.jsonl"
    summary_path = output_dir / "summary.json"
    provenance_path = output_dir / "provenance.json"
    expected_names = {"rows.jsonl", "summary.json", "provenance.json"}
    existing_names = {p.name for p in output_dir.iterdir()}
    unexpected_names = existing_names - expected_names
    non_file_entries = sorted(p.name for p in output_dir.iterdir() if not p.is_file())
    if unexpected_names or non_file_entries:
        raise ValueError(
            "refusing to write into batch directory with unexpected entries: "
            f"names={sorted(unexpected_names)}, non_files={non_file_entries}"
        )
    if existing_names:
        if not overwrite:
            raise FileExistsError(
                f"batch output already exists at {output_dir}; pass overwrite=True "
                "only when intentionally replacing this batch"
            )
        # Generate the replacement in a sibling staging directory first. The
        # previous successful triplet remains untouched unless generation
        # completes; then swap whole directories on the same filesystem.
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage-", dir=output_dir.parent))
        backup_dir = None
        try:
            staged_result = run_batch(
                batch_index, batch_size, total_replicates, seed, stage_dir, overwrite=False
            )
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.backup-", dir=output_dir.parent))
            backup_dir.rmdir()
            os.replace(output_dir, backup_dir)
            try:
                os.replace(stage_dir, output_dir)
            except Exception:
                os.replace(backup_dir, output_dir)
                raise
            shutil.rmtree(backup_dir)
            return staged_result
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
    rows = []
    source_cov = covariance("source")

    for scenario_index, (scenario, cfg) in enumerate(SCENARIOS.items()):
        target_cov = covariance(cfg["target_cov"])
        caps = scaling_caps(cfg["n_source"], cfg["n_target"])
        for ell in (1.0, 2.0):
            truth_s = gaussian_ate(source_cov, ell)
            truth_t = gaussian_ate(target_cov, ell)
            pop_mmd = gaussian_rbf_mmd(source_cov, target_cov, ell)
            for replicate in range(start, stop):
                data_seed = seed + scenario_index * 1_000_000 + int(ell * 1000) * 10_000 + replicate
                xs, xt, treatment, observed = draw_replicate(data_seed, cfg, ell)
                source_est, source_low, source_high, source_radius = source_ate_interval(observed, treatment)
                index_seed = data_seed + 91_337
                source_indices = nested_subsample_indices(len(xs), [p[0] for p in caps], index_seed)
                target_indices = nested_subsample_indices(len(xt), [p[1] for p in caps], index_seed + 1)
                for cap_index, (ms, mt) in enumerate(caps):
                    si = source_indices[ms]
                    ti = target_indices[mt]
                    d_hat = empirical_rbf_mmd(xs[si], xt[ti], ell)
                    d_upper = mmd_upper_bound(d_hat, ms, mt)
                    low, high = target_interval(source_low, source_high, d_upper, BETA)
                    rows.append({
                        "scenario": scenario, "ell": ell, "replicate": replicate,
                        "batch_index": batch_index, "cap_index": cap_index,
                        "n_source": len(xs), "n_target": len(xt),
                        "source_n_treated": int(np.sum(treatment == 1)),
                        "source_n_control": int(np.sum(treatment == 0)),
                        "mmd_n_source": ms, "mmd_n_target": mt,
                        "source_ate_truth": truth_s, "target_ate_truth": truth_t,
                        "source_ate_estimate": source_est, "source_ate_low": source_low,
                        "source_ate_high": source_high, "source_ate_radius": source_radius,
                        "population_mmd": pop_mmd, "empirical_mmd": d_hat,
                        "mmd_upper": d_upper, "target_ate_low": low, "target_ate_high": high,
                        "target_ate_width": high - low,
                        "source_interval_covers": bool(source_low <= truth_s <= source_high),
                        "target_interval_covers": bool(low <= truth_t <= high),
                        "mmd_bound_covers": bool(d_upper + 1e-12 >= pop_mmd),
                    })

    rows_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    groups = {}
    for row in rows:
        key = f'{row["scenario"]}|ell={row["ell"]:g}|nS={row["mmd_n_source"]}|nT={row["mmd_n_target"]}'
        groups.setdefault(key, []).append(row)
    summary_groups = {}
    for key, group in groups.items():
        n = len(group)
        target_success = sum(r["target_interval_covers"] for r in group)
        source_success = sum(r["source_interval_covers"] for r in group)
        mmd_success = sum(r["mmd_bound_covers"] for r in group)
        summary_groups[key] = {
            "replicates": n,
            "target_coverage": target_success / n,
            "target_coverage_wilson_95": wilson_interval(target_success, n),
            "source_coverage": source_success / n,
            "source_coverage_wilson_95": wilson_interval(source_success, n),
            "mmd_bound_coverage": mmd_success / n,
            "mmd_bound_coverage_wilson_95": wilson_interval(mmd_success, n),
            "mean_target_width": float(np.mean([r["target_ate_width"] for r in group])),
            "median_target_width": float(np.median([r["target_ate_width"] for r in group])),
            "mean_empirical_mmd": float(np.mean([r["empirical_mmd"] for r in group])),
            "mean_mmd_upper": float(np.mean([r["mmd_upper"] for r in group])),
        }
    summary = {
        "experiment": "CT-EXP-017-MMD-subsample-scaling",
        "batch_index": batch_index, "batch_size": batch_size,
        "replicate_start_inclusive": start, "replicate_stop_exclusive": stop,
        "total_replicates": total_replicates, "seed": seed,
        "alpha_source": ALPHA_SOURCE, "alpha_mmd": ALPHA_MMD,
        "groups": summary_groups,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    provenance = {
        "experiment": "CT-EXP-017-MMD-subsample-scaling",
        "batch_index": batch_index, "replicate_start_inclusive": start,
        "replicate_stop_exclusive": stop, "seed": seed,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(), "runner_sha256": runner_sha,
        "git_commit_sha": os.environ.get("GITHUB_SHA"),
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "raw_row_count": len(rows),
        "limitations": [
            "Synthetic benchmark under exact conditional-effect invariance and fixed kernel.",
            "Coverage is conditional on the specified DGP and assumptions; it is not external validation.",
            "Wilson intervals quantify Monte Carlo uncertainty, not model misspecification.",
            "MMD does not certify causal identification, support overlap or effect invariance.",
        ],
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"summary": summary, "provenance": provenance}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--total-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace an existing batch triplet")
    parser.add_argument("--output-dir", type=Path, default=Path("ct_exp017_batch"))
    args = parser.parse_args()
    result = run_batch(args.batch_index, args.batch_size, args.total_replicates, args.seed, args.output_dir, args.overwrite)
    print(json.dumps({"batch_index": args.batch_index, "raw_row_count": result["provenance"]["raw_row_count"]}))


if __name__ == "__main__":
    main()
