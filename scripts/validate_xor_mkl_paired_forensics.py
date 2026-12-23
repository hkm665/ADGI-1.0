"""Validate same-host paired MKL_CBWR first-update forensic artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ENVIRONMENT_KEYS = (
    "host_node", "platform", "cpu_model", "cpu_flags", "cpu_capability",
    "python", "torch", "torch_build_config_sha256", "torch_threads",
    "torch_interop_threads", "deterministic_algorithms", "mkldnn_enabled",
)
FINGERPRINT_KEYS = ("model_sha256", "optimizer_sha256", "rng_sha256")


def validate_payloads(payloads: dict[str, dict]) -> dict:
    expected_replicas = {"A", "B", "C", "D"}
    expected_names = {
        f"{replica}-{mode}"
        for replica in expected_replicas
        for mode in ("default", "compatible")
    }
    if set(payloads) != expected_names:
        raise ValueError(
            f"expected exactly paired artifacts {sorted(expected_names)}, "
            f"got {sorted(payloads)}"
        )

    pairs = []
    for replica in sorted(expected_replicas):
        default_name = f"{replica}-default"
        compatible_name = f"{replica}-compatible"
        default = payloads[default_name]
        compatible = payloads[compatible_name]
        for name, payload in ((default_name, default), (compatible_name, compatible)):
            if not payload.get("summary", {}).get("within_runner_exact_all", False):
                raise ValueError(f"{name}: repeated same-mode run is not exact")
        de = default["environment"]
        ce = compatible["environment"]
        mismatched_environment = [
            key for key in ENVIRONMENT_KEYS if de.get(key) != ce.get(key)
        ]
        if mismatched_environment:
            raise ValueError(
                f"{replica}: default/compatible environment differs: "
                f"{mismatched_environment}"
            )
        if de.get("runtime_env", {}).get("MKL_CBWR") is not None:
            raise ValueError(f"{default_name}: MKL_CBWR must be unset")
        if ce.get("runtime_env", {}).get("MKL_CBWR") != "COMPATIBLE":
            raise ValueError(f"{compatible_name}: MKL_CBWR must be COMPATIBLE")
        if not de.get("mkl_available", False):
            raise ValueError(f"{replica}: PyTorch build does not report MKL availability")

        if default["seed_ids"] != compatible["seed_ids"]:
            raise ValueError(f"{replica}: seed IDs differ between modes")
        drows = {int(row["seed"]): row for row in default["per_seed"]}
        crows = {int(row["seed"]): row for row in compatible["per_seed"]}
        if set(drows) != set(crows) or sorted(drows) != sorted(default["seed_ids"]):
            raise ValueError(f"{replica}: per-seed rows do not match seed_ids")

        for seed in sorted(drows):
            drow, crow = drows[seed], crows[seed]
            if not drow.get("within_runner_exact") or not crow.get("within_runner_exact"):
                raise ValueError(f"{replica}/{seed}: within-mode repeatability failed")
            for repeat in ("repeat_1", "repeat_2"):
                dr, cr = drow[repeat], crow[repeat]
                if dr.get("batch_sha256") != cr.get("batch_sha256"):
                    raise ValueError(f"{replica}/{seed}: batch digest differs")
                di, ci = dr.get("initial", {}), cr.get("initial", {})
                for key in FINGERPRINT_KEYS:
                    if di.get(key) != ci.get(key):
                        raise ValueError(
                            f"{replica}/{seed}/{repeat}: initial {key} differs"
                        )
        pairs.append({
            "replica": replica,
            "host_node": de.get("host_node"),
            "cpu_model": de.get("cpu_model"),
            "torch_build_config_sha256": de.get("torch_build_config_sha256"),
            "seed_count": len(default["seed_ids"]),
            "same_host_environment": True,
            "same_parent_optimizer_rng_and_batches": True,
            "within_mode_repeatability": True,
        })

    return {
        "experiment": "paired same-host MKL_CBWR first-update XOR forensics",
        "replica_pair_count": len(pairs),
        "pairs": pairs,
        "all_pairs_validated": len(pairs) == 4,
        "claim_boundary": (
            "Validation establishes same recorded host/software environment and "
            "identical parent/optimizer/RNG/batch fingerprints for each within-job "
            "mode pair. It does not by itself establish an MKL causal effect."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    payloads = {}
    root = Path(args.replica_dir)
    for path in sorted(root.glob("adgi-xor-first-update-forensics-*/forensics_*.json")):
        name = path.parent.name.removeprefix("adgi-xor-first-update-forensics-")
        payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    result = validate_payloads(payloads)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PAIRED_MKL_VALIDATION=" + json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
