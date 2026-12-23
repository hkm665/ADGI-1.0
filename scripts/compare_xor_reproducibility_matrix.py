"""Compare a fan-out of identical XOR reproducibility replicas.

Cloud provider is inferred only from the runner's recorded Linux platform string
(-aws- or -azure-). Unknown providers remain unknown; no provider is guessed.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path


def _provider(environment: dict) -> str:
    platform = str(environment.get("platform", "")).lower()
    match = re.search(r"-(aws|azure)(?:-|_)", platform)
    return match.group(1) if match else "unknown"


def compare_payloads(payloads: dict[str, dict]) -> dict:
    if len(payloads) < 2:
        raise ValueError("at least two replica payloads are required")
    names = sorted(payloads)
    seed_sets = {name: sorted(int(x) for x in payloads[name]["seed_ids"]) for name in names}
    expected = seed_sets[names[0]]
    if any(seed_sets[name] != expected for name in names[1:]):
        raise ValueError("all replicas must contain exactly the same seed IDs")

    by_replica = {}
    environments = {}
    for name in names:
        payload = payloads[name]
        rows = {int(row["seed"]): row for row in payload["per_seed"]}
        if sorted(rows) != expected:
            raise ValueError(f"{name}: seed_ids do not match per_seed rows")
        by_replica[name] = rows
        environments[name] = payload["environment"]

    providers = {name: _provider(environments[name]) for name in names}
    pairs = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            left_rows, right_rows = by_replica[left], by_replica[right]
            repeat1 = all(left_rows[s]["repeat_1_sha256"] == right_rows[s]["repeat_1_sha256"] for s in expected)
            repeat2 = all(left_rows[s]["repeat_2_sha256"] == right_rows[s]["repeat_2_sha256"] for s in expected)
            parent1 = all(
                left_rows[s]["repeat_1"]["parent_fingerprints"] == right_rows[s]["repeat_1"]["parent_fingerprints"]
                for s in expected
            )
            parent2 = all(
                left_rows[s]["repeat_2"]["parent_fingerprints"] == right_rows[s]["repeat_2"]["parent_fingerprints"]
                for s in expected
            )
            def trace_mismatches(repeat_key):
                mismatches = []
                first_updates = []
                missing = []
                per_seed_first = {}
                for seed in expected:
                    left_trace = left_rows[seed][repeat_key].get("parent_model_trajectory")
                    right_trace = right_rows[seed][repeat_key].get("parent_model_trajectory")
                    if left_trace is None or right_trace is None:
                        missing.append(seed)
                        continue
                    left_by_update = {int(x["update"]): x["model_sha256"] for x in left_trace}
                    right_by_update = {int(x["update"]): x["model_sha256"] for x in right_trace}
                    updates = sorted(set(left_by_update) | set(right_by_update))
                    first = next((u for u in updates if left_by_update.get(u) != right_by_update.get(u)), None)
                    if first is not None:
                        mismatches.append(seed)
                        first_updates.append(first)
                        per_seed_first[str(seed)] = first
                return mismatches, (min(first_updates) if first_updates else None), missing, per_seed_first
            trace1_seeds, trace1_first, trace1_missing, trace1_by_seed = trace_mismatches("repeat_1")
            trace2_seeds, trace2_first, trace2_missing, trace2_by_seed = trace_mismatches("repeat_2")
            pairs.append({
                "replica_a": left, "provider_a": providers[left],
                "replica_b": right, "provider_b": providers[right],
                "cross_cloud": providers[left] != "unknown" and providers[right] != "unknown" and providers[left] != providers[right],
                "repeat1_exact_all_seeds": repeat1,
                "repeat2_exact_all_seeds": repeat2,
                "parent_repeat1_match_all_seeds": parent1,
                "parent_repeat2_match_all_seeds": parent2,
                "trajectory_repeat1_mismatch_seed_count": len(trace1_seeds),
                "trajectory_repeat1_first_divergence_update_min": trace1_first,
                "trajectory_repeat1_missing_seed_count": len(trace1_missing),
                "trajectory_repeat1_first_divergence_update_by_seed": trace1_by_seed,
                "trajectory_repeat2_mismatch_seed_count": len(trace2_seeds),
                "trajectory_repeat2_first_divergence_update_min": trace2_first,
                "trajectory_repeat2_missing_seed_count": len(trace2_missing),
                "trajectory_repeat2_first_divergence_update_by_seed": trace2_by_seed,
            })

    cross_cloud = [p for p in pairs if p["cross_cloud"]]
    return {
        "experiment": "multi-replica XOR same-seed reproducibility audit",
        "seed_ids": expected,
        "replica_count": len(names),
        "replicas": {
            name: {"provider_inferred_from_platform": providers[name], "environment": environments[name]}
            for name in names
        },
        "summary": {
            "seed_count": len(expected),
            "replica_count": len(names),
            "all_pairwise_repeat1_exact": all(p["repeat1_exact_all_seeds"] for p in pairs),
            "all_pairwise_repeat2_exact": all(p["repeat2_exact_all_seeds"] for p in pairs),
            "all_pairwise_parent_repeat1_match": all(p["parent_repeat1_match_all_seeds"] for p in pairs),
            "all_pairwise_parent_repeat2_match": all(p["parent_repeat2_match_all_seeds"] for p in pairs),
            "observed_provider_labels": sorted(set(providers.values())),
            "cross_cloud_pair_count": len(cross_cloud),
            "all_observed_cross_cloud_pairs_repeat1_exact": (
                all(p["repeat1_exact_all_seeds"] for p in cross_cloud) if cross_cloud else None
            ),
            "all_observed_cross_cloud_pairs_repeat2_exact": (
                all(p["repeat2_exact_all_seeds"] for p in cross_cloud) if cross_cloud else None
            ),
            "cloud_diversity_observed": bool(cross_cloud),
        },
        "pairwise": pairs,
        "claim_boundary": (
            "Exactness is established only for the recorded replicas, seeds, code tree, and environments. "
            "Cloud labels are inferred from the runner platform string; absence of provider diversity is not "
            "evidence of cross-cloud reproducibility, and a mismatch does not identify its cause."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    root = Path(args.replica_dir)
    payloads = {}
    for path in sorted(root.glob("adgi-xor-seed-repro-*/repro_*.json")):
        name = path.parent.name.removeprefix("adgi-xor-seed-repro-")
        if name in payloads:
            raise ValueError(f"duplicate replica artifact: {name}")
        payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    result = compare_payloads(payloads)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print("MATRIX_SUMMARY=" + json.dumps(result["summary"], sort_keys=True))
    for pair in result["pairwise"]:
        print("MATRIX_PAIRWISE=" + json.dumps({
            key: value for key, value in pair.items()
            if key not in ("replica_a", "replica_b", "provider_a", "provider_b")
        } | {
            "replica_a": pair["replica_a"], "provider_a": pair["provider_a"],
            "replica_b": pair["replica_b"], "provider_b": pair["provider_b"],
        }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
