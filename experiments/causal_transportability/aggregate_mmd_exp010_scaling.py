"""Aggregate and independently validate the ten CT-EXP-017 scaling batches."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.causal_transportability.run_mmd_exp010_scaling_batch import wilson_interval
from experiments.causal_transportability.run_mmd_exp010_scaling import scaling_caps
from experiments.causal_transportability.run_mmd_exp010 import SCENARIOS


def aggregate(root: Path, expected_batches: int = 10, total_replicates: int = 1000) -> dict:
    provenance_files = sorted(root.glob("**/provenance.json"))
    row_files = sorted(root.glob("**/rows.jsonl"))
    if len(provenance_files) != expected_batches or len(row_files) != expected_batches:
        raise ValueError(f"expected {expected_batches} batch artifacts, got {len(provenance_files)} provenance and {len(row_files)} row files")
    batches = set()
    rows = []
    provenance_by_batch = {}
    for pfile in provenance_files:
        prov = json.loads(pfile.read_text(encoding="utf-8"))
        batch = int(prov["batch_index"])
        if batch in batches:
            raise ValueError(f"duplicate batch index {batch}")
        batches.add(batch)
        provenance_by_batch[batch] = prov
        rfile = pfile.parent / "rows.jsonl"
        if not rfile.exists():
            raise ValueError(f"missing rows file for batch {batch}")
        if hashlib.sha256(rfile.read_bytes()).hexdigest() != prov["rows_sha256"]:
            raise ValueError(f"rows digest mismatch in batch {batch}")
        sfile = pfile.parent / "summary.json"
        if hashlib.sha256(sfile.read_bytes()).hexdigest() != prov["summary_sha256"]:
            raise ValueError(f"summary digest mismatch in batch {batch}")
        batch_rows = [json.loads(line) for line in rfile.read_text(encoding="utf-8").splitlines() if line]
        expected_start = batch * (total_replicates // expected_batches)
        expected_stop = (batch + 1) * (total_replicates // expected_batches)
        if int(prov["replicate_start_inclusive"]) != expected_start or int(prov["replicate_stop_exclusive"]) != expected_stop:
            raise ValueError(f"incorrect replicate range in batch {batch}")
        if any(int(r["batch_index"]) != batch or not expected_start <= int(r["replicate"]) < expected_stop for r in batch_rows):
            raise ValueError(f"row-to-batch assignment mismatch in batch {batch}")
        if len(batch_rows) != (expected_stop - expected_start) * 3 * 2 * 4:
            raise ValueError(f"unexpected row count in batch {batch}: {len(batch_rows)}")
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
    keys = [(r["scenario"], r["ell"], r["replicate"], r["mmd_n_source"], r["mmd_n_target"]) for r in rows]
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
    return {
        "experiment": "CT-EXP-017-MMD-subsample-scaling",
        "status": "VALIDATED_COMPLETE",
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
            "Results do not constitute external or production validation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("batch-artifacts"))
    parser.add_argument("--output", type=Path, default=Path("ct_exp017_scaling_summary.json"))
    args = parser.parse_args()
    result = aggregate(args.input_dir)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "raw_row_count", "group_count", "replicates_per_group")}))


if __name__ == "__main__":
    main()
