"""Summarize same-host default/COMPATIBLE/default XOR numerical contrasts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts.compare_xor_first_update_forensics import compare_payloads

MODES = ("default_before", "compatible", "default_after")
ENV_MATCH_FIELDS = (
    "cpu_model", "platform", "python", "torch", "torch_build_config_sha256",
    "cpu_flags", "cpu_capability", "torch_threads", "torch_interop_threads",
    "mkldnn_enabled", "deterministic_algorithms",
)

def compare_host(payloads: dict) -> dict:
    if set(payloads) != set(MODES):
        raise ValueError(f"each host must provide exactly {MODES}")
    envs = {mode: payloads[mode]["environment"] for mode in MODES}
    for mode in MODES:
        if not payloads[mode]["summary"].get("within_runner_exact_all"):
            raise ValueError(f"{mode}: within-process repeatability failed")
    for field in ENV_MATCH_FIELDS:
        values = {mode: envs[mode].get(field) for mode in MODES}
        if len({json.dumps(value, sort_keys=True) for value in values.values()}) != 1:
            raise ValueError(f"host environment changed across modes: {field}={values}")
    expected_modes = {
        "default_before": None,
        "compatible": "COMPATIBLE",
        "default_after": None,
    }
    for mode, expected in expected_modes.items():
        actual = envs[mode].get("runtime_env", {}).get("MKL_CBWR")
        if actual != expected:
            raise ValueError(f"{mode}: expected MKL_CBWR={expected!r}, got {actual!r}")
    comparison = compare_payloads(payloads)
    pairs = {
        (item["replica_a"], item["replica_b"]): item
        for item in comparison["pairwise"]
    }
    before_compatible = pairs[("compatible", "default_before")]
    compatible_after = pairs[("compatible", "default_after")]
    before_after = pairs[("default_after", "default_before")]
    for label, item in pairs.items():
        unsafe = [stage for stage in item["first_mismatch_stage_counts"]
                  if stage.startswith("initial.") or stage == "batch_sha256"]
        if unsafe:
            raise ValueError(f"{label}: parent/optimizer/RNG/input fingerprints differ: {unsafe}")
    return {
        "environment": envs["default_before"],
        "default_repeat": {
            "mismatch_seed_count": before_after["mismatch_seed_count"],
            "first_mismatch_stage_counts": before_after["first_mismatch_stage_counts"],
            "exact": before_after["all_first_updates_exact"],
        },
        "default_before_vs_compatible": {
            "mismatch_seed_count": before_compatible["mismatch_seed_count"],
            "first_mismatch_stage_counts": before_compatible["first_mismatch_stage_counts"],
            "exact": before_compatible["all_first_updates_exact"],
            "numeric_summary_deltas_by_seed": before_compatible["numeric_summary_deltas_by_seed"],
        },
        "compatible_vs_default_after": {
            "mismatch_seed_count": compatible_after["mismatch_seed_count"],
            "first_mismatch_stage_counts": compatible_after["first_mismatch_stage_counts"],
            "exact": compatible_after["all_first_updates_exact"],
            "numeric_summary_deltas_by_seed": compatible_after["numeric_summary_deltas_by_seed"],
        },
        "parent_input_rng_checks": "PASS",
        "pairwise_first_mismatch_stages": {
            f"{a}__{b}": item["first_mismatch_stage_counts"]
            for (a, b), item in pairs.items()
        },
    }

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    root = Path(args.input_dir)
    results = {}
    for pair_dir in sorted(root.glob("adgi-xor-paired-mkl-*")):
        pair = pair_dir.name.removeprefix("adgi-xor-paired-mkl-")
        payloads = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in pair_dir.glob("*.json")
        }
        results[pair] = compare_host(payloads)
    if len(results) != 4:
        raise ValueError(f"expected four same-host pairs, found {sorted(results)}")
    host_results = list(results.values())
    output = {
        "experiment": "paired same-host MKL_CBWR default/COMPATIBLE/default XOR first-update contrast",
        "host_pair_count": len(results),
        "seed_ids": sorted(int(x) for x in next(iter(
            json.loads(next(iter(root.glob("adgi-xor-paired-mkl-*/*.json"))).read_text())
            for _ in [0]
        ))["seed_ids"]),
        "hosts": results,
        "cross_host_paired_deltas": {
            "default_repeat_mismatch_seed_counts": [
                x["default_repeat"]["mismatch_seed_count"] for x in host_results
            ],
            "default_to_compatible_mismatch_seed_counts": [
                x["default_before_vs_compatible"]["mismatch_seed_count"] for x in host_results
            ],
            "compatible_to_default_mismatch_seed_counts": [
                x["compatible_vs_default_after"]["mismatch_seed_count"] for x in host_results
            ],
        },
        "claim_boundary": (
            "Same-host sequential pairing controls host allocation and software build within each triplet. "
            "It tests this environment-variable contrast only; it does not prove MKL is used by the relevant "
            "PyTorch operators, nor establish CPU-family causality or production determinism."
        ),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PAIRED_MKL_SUMMARY=" + json.dumps(output["cross_host_paired_deltas"], sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
