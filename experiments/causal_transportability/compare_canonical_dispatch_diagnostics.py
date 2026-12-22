"""Compare non-formal canonical SVD factors across dispatch diagnostic JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compare_diagnostics(paths: dict[str, Path]) -> dict:
    loaded = {}
    for label, path in paths.items():
        if not path.exists():
            loaded[label] = None
            continue
        payload = json.loads(path.read_text())
        if payload.get("status") == "SKIPPED_UNSUPPORTED_HOST_ISA":
            loaded[label] = {"status": payload["status"]}
        else:
            if payload.get("status") != "NON_FORMAL_FIXED_DRAW_FACTOR_DIAGNOSTIC":
                raise ValueError(f"{label} has an unexpected diagnostic status")
            loaded[label] = payload

    if loaded.get("default") is None or loaded.get("haswell") is None:
        raise ValueError("default and Haswell diagnostic files are required")
    comparisons = {}
    for left, right in (("default", "haswell"), ("default", "skylakex"), ("haswell", "skylakex")):
        a, b = loaded.get(left), loaded.get(right)
        key = f"{left}_vs_{right}"
        if a is None or b is None:
            comparisons[key] = {"status": "NOT_AVAILABLE"}
            continue
        if b.get("status") == "SKIPPED_UNSUPPORTED_HOST_ISA":
            comparisons[key] = {"status": "SKIPPED_UNSUPPORTED_HOST_ISA"}
            continue
        per_domain = {}
        for domain in ("source", "moderate", "severe"):
            da = a["covariance_diagnostics"][domain]
            db = b["covariance_diagnostics"][domain]
            fa = np.asarray(da["canonical_svd_factor"], dtype=np.float64)
            fb = np.asarray(db["canonical_svd_factor"], dtype=np.float64)
            sa = np.asarray(da["canonical_svd_sample"], dtype=np.float64)
            sb = np.asarray(db["canonical_svd_sample"], dtype=np.float64)
            per_domain[domain] = {
                "covariance_hash_equal": da["covariance_sha256"] == db["covariance_sha256"],
                "standard_normal_hash_equal": da["standard_normal_sha256"] == db["standard_normal_sha256"],
                "canonical_factor_hash_equal": da["canonical_svd_factor_sha256"] == db["canonical_svd_factor_sha256"],
                "canonical_factor_bitwise_equal": bool(np.array_equal(fa, fb)),
                "canonical_factor_max_abs_delta": float(np.max(np.abs(fa - fb))),
                "canonical_factor_frobenius_delta": float(np.linalg.norm(fa - fb, ord="fro")),
                "canonical_factor_relative_frobenius_delta": float(
                    np.linalg.norm(fa - fb, ord="fro") / max(np.linalg.norm(fa, ord="fro"), np.finfo(float).tiny)
                ),
                "canonical_reconstruction_left": da["canonical_svd_reconstruction_frobenius"],
                "canonical_reconstruction_right": db["canonical_svd_reconstruction_frobenius"],
                "canonical_sample_hash_equal": da["canonical_svd_sample_sha256"] == db["canonical_svd_sample_sha256"],
                "canonical_sample_bitwise_equal": da["canonical_svd_sample_sha256"] == db["canonical_svd_sample_sha256"],
                "canonical_sample_max_abs_delta": float(np.max(np.abs(sa - sb))),
                "canonical_sample_frobenius_delta": float(np.linalg.norm(sa - sb, ord="fro")),
                "canonical_sample_relative_frobenius_delta": float(
                    np.linalg.norm(sa - sb, ord="fro") / max(np.linalg.norm(sa, ord="fro"), np.finfo(float).tiny)
                ),
            }
        mmd = {}
        for target in ("moderate", "severe"):
            name = f"source_vs_{target}_canonical_svd_empirical_mmd"
            mmd[target] = {
                "left": a["pairwise_empirical_mmd"][name],
                "right": b["pairwise_empirical_mmd"][name],
                "absolute_delta": abs(
                    a["pairwise_empirical_mmd"][name] - b["pairwise_empirical_mmd"][name]
                ),
            }
        comparisons[key] = {
            "status": "COMPARED",
            "left_architecture": a["numerical_environment"]["threadpool_runtime"][0].get("architecture"),
            "right_architecture": b["numerical_environment"]["threadpool_runtime"][0].get("architecture"),
            "same_covariance_and_Z_all_domains": all(
                item["covariance_hash_equal"] and item["standard_normal_hash_equal"]
                for item in per_domain.values()
            ),
            "per_domain": per_domain,
            "canonical_empirical_mmd": mmd,
        }
    return {
        "status": "NON_FORMAL_CANONICAL_DISPATCH_COMPARISON",
        "interpretation_boundary": (
            "Numerical comparison only. Last-bit factor differences are not bitwise reproducibility. "
            "This diagnostic does not alter or select the frozen sampler."
        ),
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--default", type=Path, required=True)
    parser.add_argument("--haswell", type=Path, required=True)
    parser.add_argument("--skylakex", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_diagnostics({
        "default": args.default,
        "haswell": args.haswell,
        "skylakex": args.skylakex,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + chr(10))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
