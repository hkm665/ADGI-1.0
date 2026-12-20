"""Aggregate and independently validate the ten CT-EXP-017 scaling batches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.causal_transportability.run_mmd_exp010_scaling_batch import FROZEN_SEED, wilson_interval
from experiments.causal_transportability.run_mmd_exp010_scaling import scaling_caps
from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD, ALPHA_SOURCE, BETA, SCENARIOS, covariance, gaussian_ate,
    draw_replicate, gaussian_rbf_mmd, mmd_upper_bound, source_ate_interval, target_interval,
)


@lru_cache(maxsize=20000)
def _replay_source_stats(scenario: str, ell: float, replicate: int, seed: int) -> tuple:
    scenario_index = list(SCENARIOS).index(scenario)
    cfg = SCENARIOS[scenario]
    data_seed = seed + scenario_index * 1_000_000 + int(ell * 1000) * 10_000 + replicate
    _, _, treatment, outcome = draw_replicate(data_seed, cfg, ell)
    estimate, low, high, radius = source_ate_interval(outcome, treatment)
    return (
        estimate, low, high, radius,
        int(np.sum(treatment == 1)), int(np.sum(treatment == 0)),
    )


def _validate_batch_summary(summary: dict, rows: list[dict], batch: int) -> None:
    grouped = {}
    for row in rows:
        key = f'{row["scenario"]}|ell={row["ell"]:g}|nS={row["mmd_n_source"]}|nT={row["mmd_n_target"]}'
        grouped.setdefault(key, []).append(row)
    recorded = summary.get("groups", {})
    if set(recorded) != set(grouped):
        raise ValueError(f"batch summary cell set mismatch in batch {batch}")
    for key, group in grouped.items():
        n = len(group)
        expected = {
            "replicates": n,
            "target_coverage": sum(bool(r["target_interval_covers"]) for r in group) / n,
            "target_coverage_wilson_95": wilson_interval(sum(bool(r["target_interval_covers"]) for r in group), n),
            "source_coverage": sum(bool(r["source_interval_covers"]) for r in group) / n,
            "source_coverage_wilson_95": wilson_interval(sum(bool(r["source_interval_covers"]) for r in group), n),
            "mmd_bound_coverage": sum(bool(r["mmd_bound_covers"]) for r in group) / n,
            "mmd_bound_coverage_wilson_95": wilson_interval(sum(bool(r["mmd_bound_covers"]) for r in group), n),
            "mean_target_width": float(np.mean([r["target_ate_width"] for r in group])),
            "median_target_width": float(np.median([r["target_ate_width"] for r in group])),
            "mean_empirical_mmd": float(np.mean([r["empirical_mmd"] for r in group])),
            "mean_mmd_upper": float(np.mean([r["mmd_upper"] for r in group])),
        }
        actual = recorded[key]
        for field, value in expected.items():
            observed = actual.get(field)
            if isinstance(value, tuple):
                if not isinstance(observed, (list, tuple)) or len(observed) != 2 or not np.allclose(observed, value, rtol=0.0, atol=1e-12):
                    raise ValueError(f"batch summary {field} mismatch for {key} in batch {batch}")
            elif isinstance(value, (int, float)):
                if not np.isclose(float(observed), float(value), rtol=0.0, atol=1e-12):
                    raise ValueError(f"batch summary {field} mismatch for {key} in batch {batch}")
            elif observed != value:
                raise ValueError(f"batch summary {field} mismatch for {key} in batch {batch}")


def aggregate(root: Path, expected_batches: int = 10, total_replicates: int = 1000) -> dict:
    run_attempt = int(os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    expected_directory_names = {f"ct-exp017-scaling-batch-{i}-attempt-{run_attempt}" for i in range(expected_batches)}
    if not root.is_dir():
        raise ValueError(f"batch artifact root is not a directory: {root}")
    root_entries = list(root.iterdir())
    actual_directory_names = {p.name for p in root_entries if p.is_dir()}
    unexpected_root_entries = sorted(p.name for p in root_entries if not p.is_dir())
    if actual_directory_names != expected_directory_names or unexpected_root_entries:
        raise ValueError(
            "batch artifact root contents do not match the expected batch artifact set: "
            f"missing={sorted(expected_directory_names - actual_directory_names)}, "
            f"unexpected_dirs={sorted(actual_directory_names - expected_directory_names)}, "
            f"unexpected_files={unexpected_root_entries}"
        )
    provenance_files = sorted(root.glob("**/provenance.json"))
    row_files = sorted(root.glob("**/rows.jsonl"))
    summary_files = sorted(root.glob("**/summary.json"))
    if (len(provenance_files) != expected_batches
            or len(row_files) != expected_batches
            or len(summary_files) != expected_batches):
        raise ValueError(
            f"expected {expected_batches} complete batch artifacts, got "
            f"{len(provenance_files)} provenance, {len(row_files)} row files "
            f"and {len(summary_files)} summaries"
        )
    # Each uploaded batch artifact must be a flat, self-contained triplet.
    # This rejects nested/stray files that could otherwise be silently ignored
    # by the recursive globs while still yielding the expected three counts.
    for directory in {p.parent for p in provenance_files}:
        names = sorted(p.name for p in directory.iterdir() if p.is_file())
        subdirs = [p.name for p in directory.iterdir() if p.is_dir()]
        if names != ["provenance.json", "rows.jsonl", "summary.json"] or subdirs:
            raise ValueError(f"unexpected batch artifact directory contents: {directory}")
    batches = set()
    rows = []
    provenance_by_batch = {}
    runner_path = Path(__file__).with_name("run_mmd_exp010_scaling_batch.py")
    expected_runner_sha = hashlib.sha256(runner_path.read_bytes()).hexdigest()
    expected_commit = os.environ.get("GITHUB_SHA")
    for pfile in provenance_files:
        prov = json.loads(pfile.read_text(encoding="utf-8"))
        batch = int(prov["batch_index"])
        expected_artifact_dir = f"ct-exp017-scaling-batch-{batch}-attempt-{run_attempt}"
        if pfile.parent.name != expected_artifact_dir:
            raise ValueError(
                f"artifact directory name does not match batch {batch}: "
                f"{pfile.parent.name!r} != {expected_artifact_dir!r}"
            )
        if batch in batches:
            raise ValueError(f"duplicate batch index {batch}")
        batches.add(batch)
        provenance_by_batch[batch] = prov
        if int(prov.get("seed", -1)) != FROZEN_SEED:
            raise ValueError(f"batch seed differs from preregistered seed in batch {batch}")
        rfile = pfile.parent / "rows.jsonl"
        if not rfile.exists():
            raise ValueError(f"missing rows file for batch {batch}")
        if hashlib.sha256(rfile.read_bytes()).hexdigest() != prov["rows_sha256"]:
            raise ValueError(f"rows digest mismatch in batch {batch}")
        sfile = pfile.parent / "summary.json"
        if hashlib.sha256(sfile.read_bytes()).hexdigest() != prov["summary_sha256"]:
            raise ValueError(f"summary digest mismatch in batch {batch}")
        batch_summary = json.loads(sfile.read_text(encoding="utf-8"))
        batch_rows = [json.loads(line) for line in rfile.read_text(encoding="utf-8").splitlines() if line]
        if batch_summary.get("experiment") != "CT-EXP-017-MMD-subsample-scaling" or int(batch_summary.get("batch_index", -1)) != batch:
            raise ValueError(f"batch summary identity mismatch in batch {batch}")
        if int(batch_summary.get("seed", -1)) != int(prov["seed"]):
            raise ValueError(f"batch summary seed mismatch in batch {batch}")
        expected_batch_size = total_replicates // expected_batches
        expected_start = batch * expected_batch_size
        expected_stop = (batch + 1) * expected_batch_size
        expected_summary_metadata = {
            "batch_size": expected_batch_size,
            "replicate_start_inclusive": expected_start,
            "replicate_stop_exclusive": expected_stop,
            "total_replicates": total_replicates,
            "alpha_source": ALPHA_SOURCE,
            "alpha_mmd": ALPHA_MMD,
        }
        for field, expected_value in expected_summary_metadata.items():
            observed = batch_summary.get(field)
            if isinstance(expected_value, float):
                if observed is None or not np.isclose(float(observed), expected_value, rtol=0.0, atol=1e-15):
                    raise ValueError(f"batch summary {field} mismatch in batch {batch}")
            elif observed != expected_value:
                raise ValueError(f"batch summary {field} mismatch in batch {batch}")
        if prov.get("experiment") != "CT-EXP-017-MMD-subsample-scaling":
            raise ValueError(f"unexpected experiment identity in batch {batch}")
        if prov.get("runner_sha256") != expected_runner_sha:
            raise ValueError(f"batch runner digest does not match aggregator checkout in batch {batch}")
        if expected_commit is not None and prov.get("git_commit_sha") != expected_commit:
            raise ValueError(f"batch Git commit does not match aggregation workflow checkout in batch {batch}")
        if int(prov["replicate_start_inclusive"]) != expected_start or int(prov["replicate_stop_exclusive"]) != expected_stop:
            raise ValueError(f"incorrect replicate range in batch {batch}")
        if int(prov.get("raw_row_count", -1)) != len(batch_rows):
            raise ValueError(f"provenance row count mismatch in batch {batch}")
        if any(int(r["batch_index"]) != batch or not expected_start <= int(r["replicate"]) < expected_stop for r in batch_rows):
            raise ValueError(f"row-to-batch assignment mismatch in batch {batch}")
        if len(batch_rows) != (expected_stop - expected_start) * 3 * 2 * 4:
            raise ValueError(f"unexpected row count in batch {batch}: {len(batch_rows)}")

        # Validate each row's semantic cell identity, not merely the set of
        # observed sample-size labels. A recomputed digest must not let a
        # mislabeled cap_index or scenario sample size enter the aggregate.
        for row in batch_rows:
            scenario = row.get("scenario")
            if scenario not in SCENARIOS:
                raise ValueError(f"unknown scenario in batch {batch}: {scenario}")
            cfg = SCENARIOS[scenario]
            ell = float(row["ell"])
            if ell not in (1.0, 2.0):
                raise ValueError(f"unexpected bandwidth in batch {batch}: {ell}")
            cap_index = int(row["cap_index"])
            caps = scaling_caps(cfg["n_source"], cfg["n_target"])
            if not 0 <= cap_index < len(caps):
                raise ValueError(f"invalid cap_index in batch {batch}: {cap_index}")
            if (int(row["n_source"]), int(row["n_target"])) != (cfg["n_source"], cfg["n_target"]):
                raise ValueError(f"scenario sample-size mismatch in batch {batch}")
            if (int(row["mmd_n_source"]), int(row["mmd_n_target"])) != caps[cap_index]:
                raise ValueError(f"cap_index/sample-size mismatch in batch {batch}")
            numeric_fields = (
                "source_ate_truth", "target_ate_truth", "source_ate_estimate",
                "source_ate_low", "source_ate_high", "source_ate_radius",
                "population_mmd", "empirical_mmd", "mmd_upper",
                "target_ate_low", "target_ate_high", "target_ate_width",
            )
            if not all(np.isfinite(float(row[field])) for field in numeric_fields):
                raise ValueError(f"non-finite numeric result in batch {batch}")
            if float(row["source_ate_low"]) > float(row["source_ate_high"]):
                raise ValueError(f"invalid source interval in batch {batch}")
            if float(row["target_ate_low"]) > float(row["target_ate_high"]):
                raise ValueError(f"invalid target interval in batch {batch}")
            if not np.isclose(float(row["target_ate_width"]),
                              float(row["target_ate_high"]) - float(row["target_ate_low"]),
                              rtol=0.0, atol=1e-12):
                raise ValueError(f"target interval width mismatch in batch {batch}")
            if float(row["empirical_mmd"]) < 0 or float(row["population_mmd"]) < 0 or float(row["mmd_upper"]) + 1e-12 < float(row["empirical_mmd"]):
                raise ValueError(f"invalid MMD bound ordering in batch {batch}")

            # Recompute the analytic DGP oracles and the actual interval
            # construction. A digest-consistent artifact must not be able to
            # substitute a different truth or silently widen/narrow a bound.
            source_truth = gaussian_ate(covariance("source"), ell)
            target_truth = gaussian_ate(covariance(cfg["target_cov"]), ell)
            population_mmd = gaussian_rbf_mmd(covariance("source"), covariance(cfg["target_cov"]), ell)
            for field, expected_value in (
                ("source_ate_truth", source_truth),
                ("target_ate_truth", target_truth),
                ("population_mmd", population_mmd),
            ):
                if not np.isclose(float(row[field]), expected_value, rtol=0.0, atol=1e-12):
                    raise ValueError(f"{field} disagrees with analytic DGP oracle in batch {batch}")
            replicate = int(row["replicate"])
            batch_seed = int(provenance_by_batch[batch]["seed"])
            expected_estimate, expected_low, expected_high, expected_radius, expected_n1_replay, expected_n0_replay = _replay_source_stats(scenario, ell, replicate, batch_seed)
            if not np.isclose(float(row["source_ate_estimate"]), expected_estimate, rtol=0.0, atol=1e-12):
                raise ValueError(f"source ATE estimate does not reproduce from frozen seed in batch {batch}")
            if (int(row.get("source_n_treated", -1)), int(row.get("source_n_control", -1))) != (expected_n1_replay, expected_n0_replay):
                raise ValueError(f"source randomized arm-count mismatch in batch {batch}")
            estimate = float(row["source_ate_estimate"])
            radius = float(row["source_ate_radius"])
            source_low, source_high = float(row["source_ate_low"]), float(row["source_ate_high"])
            expected_n1 = cfg["n_source"] // 2
            expected_n0 = cfg["n_source"] - expected_n1
            if (int(row.get("source_n_treated", -1)), int(row.get("source_n_control", -1))) != (expected_n1, expected_n0):
                raise ValueError(f"source randomized arm-count mismatch in batch {batch}")
            source_proxy = (1.0 + BETA * BETA / 4.0) / expected_n1 + 1.0 / expected_n0
            expected_source_radius = float(np.sqrt(2.0 * source_proxy * np.log(2.0 / ALPHA_SOURCE)))
            if not np.isclose(radius, expected_source_radius, rtol=0.0, atol=1e-12):
                raise ValueError(f"source ATE radius formula mismatch in batch {batch}")
            if not np.isclose(float(row["source_ate_low"]), expected_low, rtol=0.0, atol=1e-12) or not np.isclose(float(row["source_ate_high"]), expected_high, rtol=0.0, atol=1e-12):
                raise ValueError(f"source interval does not reproduce from frozen seed in batch {batch}")
            if not np.isclose(source_low, estimate - radius, rtol=0.0, atol=1e-12) or not np.isclose(source_high, estimate + radius, rtol=0.0, atol=1e-12):
                raise ValueError(f"source interval construction mismatch in batch {batch}")
            expected_mmd_upper = mmd_upper_bound(float(row["empirical_mmd"]), int(row["mmd_n_source"]), int(row["mmd_n_target"]), ALPHA_MMD)
            if not np.isclose(float(row["mmd_upper"]), expected_mmd_upper, rtol=0.0, atol=1e-12):
                raise ValueError(f"MMD upper bound formula mismatch in batch {batch}")
            expected_target_low, expected_target_high = target_interval(source_low, source_high, expected_mmd_upper, BETA, drift_bound=0.0)
            if not np.isclose(float(row["target_ate_low"]), expected_target_low, rtol=0.0, atol=1e-12) or not np.isclose(float(row["target_ate_high"]), expected_target_high, rtol=0.0, atol=1e-12):
                raise ValueError(f"target interval construction mismatch in batch {batch}")
            if bool(row["source_interval_covers"]) != (
                float(row["source_ate_low"]) <= float(row["source_ate_truth"]) <= float(row["source_ate_high"])
            ):
                raise ValueError(f"source coverage flag mismatch in batch {batch}")
            if bool(row["target_interval_covers"]) != (
                float(row["target_ate_low"]) <= float(row["target_ate_truth"]) <= float(row["target_ate_high"])
            ):
                raise ValueError(f"target coverage flag mismatch in batch {batch}")
            if bool(row["mmd_bound_covers"]) != (
                float(row["mmd_upper"]) + 1e-12 >= float(row["population_mmd"])
            ):
                raise ValueError(f"MMD coverage flag mismatch in batch {batch}")
        # Validate summary only after raw-row semantic checks so row tamper tests
        # reach their intended invariant before summary reconciliation.
        _validate_batch_summary(batch_summary, batch_rows, batch)
        rows.extend(batch_rows)
    if batches != set(range(expected_batches)):
        raise ValueError(f"batch set incomplete: {sorted(batches)}")
    if len({p["runner_sha256"] for p in provenance_by_batch.values()}) != 1:
        raise ValueError("runner digest differs across batches")
    if len({int(p["seed"]) for p in provenance_by_batch.values()}) != 1:
        raise ValueError("seed differs across batches")
    expected = expected_batches * (total_replicates // expected_batches) * sum(len(scaling_caps(c["n_source"], c["n_target"])) for c in SCENARIOS.values()) * 2
    if len(rows) != expected:
        raise ValueError(f"raw row count {len(rows)} != expected {expected}")
    keys = [(r["scenario"], r["ell"], r["replicate"], r["cap_index"], r["mmd_n_source"], r["mmd_n_target"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate scenario/ell/replicate/cap key")
    groups = {}
    for row in rows:
        key = f'{row["scenario"]}|ell={row["ell"]:g}|nS={row["mmd_n_source"]}|nT={row["mmd_n_target"]}'
        groups.setdefault(key, []).append(row)
    expected_group_keys = {
        f"{scenario}|ell={ell:g}|nS={ns}|nT={nt}"
        for scenario, cfg in SCENARIOS.items()
        for ell in (1.0, 2.0)
        for ns, nt in scaling_caps(cfg["n_source"], cfg["n_target"])
    }
    if set(groups) != expected_group_keys:
        missing = sorted(expected_group_keys - set(groups))
        unexpected = sorted(set(groups) - expected_group_keys)
        raise ValueError(f"unexpected scaling cells; missing={missing}, unexpected={unexpected}")
    expected_group_count = len(expected_group_keys)
    results = {}
    for key, group in sorted(groups.items()):
        group.sort(key=lambda r: r["replicate"])
        if len(group) != total_replicates or [r["replicate"] for r in group] != list(range(total_replicates)):
            raise ValueError(f"incomplete replicate sequence for {key}")
        n = len(group)
        tc = sum(bool(r["target_interval_covers"]) for r in group)
        sc = sum(bool(r["source_interval_covers"]) for r in group)
        mc = sum(bool(r["mmd_bound_covers"]) for r in group)
        results[key] = {
            "replicates": n,
            "target_coverage": tc / n, "target_coverage_wilson_95": wilson_interval(tc, n),
            "source_coverage": sc / n, "source_coverage_wilson_95": wilson_interval(sc, n),
            "mmd_bound_coverage": mc / n, "mmd_bound_coverage_wilson_95": wilson_interval(mc, n),
            "mean_target_width": float(np.mean([r["target_ate_width"] for r in group])),
            "median_target_width": float(np.median([r["target_ate_width"] for r in group])),
            "mean_empirical_mmd": float(np.mean([r["empirical_mmd"] for r in group])),
            "mean_mmd_upper": float(np.mean([r["mmd_upper"] for r in group])),
            "population_mmd": float(group[0]["population_mmd"]),
        }
    # Paired scaling contrasts use the same DGP replicate across nested MMD caps.
    # These are descriptive Monte Carlo contrasts, not post-hoc hypothesis tests.
    paired_scaling_contrasts = {}
    for scenario in SCENARIOS:
        for ell in (1.0, 2.0):
            cell_groups = []
            for cap_index, (ns, nt) in enumerate(scaling_caps(
                SCENARIOS[scenario]["n_source"], SCENARIOS[scenario]["n_target"]
            )):
                key = f"{scenario}|ell={ell:g}|nS={ns}|nT={nt}"
                cell_groups.append((cap_index, key, groups[key]))
            base_index, base_key, base_rows = cell_groups[0]
            base_by_rep = {int(r["replicate"]): r for r in base_rows}
            contrasts = []
            for cap_index, key, cap_rows in cell_groups[1:]:
                cap_by_rep = {int(r["replicate"]): r for r in cap_rows}
                if set(cap_by_rep) != set(base_by_rep):
                    raise ValueError(f"paired replicate set mismatch for {key}")
                ordered = sorted(base_by_rep)
                width_reductions = np.asarray([
                    float(base_by_rep[i]["target_ate_width"]) - float(cap_by_rep[i]["target_ate_width"])
                    for i in ordered
                ], dtype=float)
                coverage_deltas = np.asarray([
                    int(bool(cap_by_rep[i]["target_interval_covers"]))
                    - int(bool(base_by_rep[i]["target_interval_covers"]))
                    for i in ordered
                ], dtype=float)
                mmd_reductions = np.asarray([
                    float(base_by_rep[i]["empirical_mmd"]) - float(cap_by_rep[i]["empirical_mmd"])
                    for i in ordered
                ], dtype=float)
                upper_reductions = np.asarray([
                    float(base_by_rep[i]["mmd_upper"]) - float(cap_by_rep[i]["mmd_upper"])
                    for i in ordered
                ], dtype=float)
                n_pair = len(ordered)
                def mean_ci(values):
                    mean = float(np.mean(values))
                    se = float(np.std(values, ddof=1) / np.sqrt(n_pair)) if n_pair > 1 else 0.0
                    return {"mean": mean, "standard_error": se,
                            "normal_95_ci": [mean - 1.959963984540054 * se,
                                             mean + 1.959963984540054 * se]}
                width_stats = mean_ci(width_reductions)
                coverage_stats = mean_ci(coverage_deltas)
                mmd_stats = mean_ci(mmd_reductions)
                upper_stats = mean_ci(upper_reductions)
                contrasts.append({
                    "cap_index": cap_index,
                    "n_source": int(cap_rows[0]["mmd_n_source"]),
                    "n_target": int(cap_rows[0]["mmd_n_target"]),
                    "paired_replicates": n_pair,
                    "target_width_reduction_vs_512": width_stats,
                    "target_coverage_difference_vs_512": {
                        **coverage_stats,
                        "improved_replicates": int(np.sum(coverage_deltas > 0)),
                        "worsened_replicates": int(np.sum(coverage_deltas < 0)),
                        "unchanged_replicates": int(np.sum(coverage_deltas == 0)),
                    },
                    "empirical_mmd_reduction_vs_512": mmd_stats,
                    "mmd_upper_reduction_vs_512": upper_stats,
                    "interpretation": "paired descriptive contrast; normal Monte Carlo interval; not multiplicity-adjusted and not a causal-identification test; do not select a cap post hoc and reuse its marginal interval as simultaneous coverage",
                })
            paired_scaling_contrasts[f"{scenario}|ell={ell:g}"] = {
                "baseline_cap_index": base_index,
                "baseline_n_source": int(base_rows[0]["mmd_n_source"]),
                "baseline_n_target": int(base_rows[0]["mmd_n_target"]),
                "contrasts": contrasts,
            }
    return {
        "experiment": "CT-EXP-017-MMD-subsample-scaling",
        "status": "VALIDATED_COMPLETE",
        "paired_scaling_contrasts": paired_scaling_contrasts,
        "raw_row_count": len(rows),
        "unique_key_count": len(set(keys)),
        "batch_count": len(batches),
        "group_count": len(groups),
        "replicates_per_group": total_replicates,
        "results": results,
        "limitations": [
            "Synthetic benchmark under exact conditional-effect invariance and fixed kernels.",
            "Wilson intervals quantify Monte Carlo uncertainty, not model misspecification.",
            "MMD does not certify causal identification, support overlap or effect invariance.",
            "Per-cap target intervals have marginal coverage; post-hoc cap selection requires simultaneous or selection-adjusted inference.",
            "Results do not constitute external or production validation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("batch-artifacts"))
    parser.add_argument("--output", type=Path, default=Path("ct_exp017_scaling_summary.json"))
    parser.add_argument("--expected-batches", type=int, default=10)
    parser.add_argument("--total-replicates", type=int, default=1000)
    args = parser.parse_args()
    result = aggregate(args.input_dir, expected_batches=args.expected_batches, total_replicates=args.total_replicates)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "raw_row_count", "group_count", "replicates_per_group")}))


if __name__ == "__main__":
    main()
