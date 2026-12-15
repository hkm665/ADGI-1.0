"""Compare native Transformer training traces across runtime artifacts.

Offline diagnostic only: it does not change training behavior or acceptance gates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _trace_index(document: dict[str, Any]) -> dict[tuple[int, str], dict[int, dict[str, Any]]]:
    indexed = {}
    for seed_result in document.get("per_seed", []):
        seed = int(seed_result["seed"])
        for mode, snapshots in seed_result.get("training_trace", {}).items():
            indexed[(seed, mode)] = {int(item["step"]): item for item in snapshots}
    return indexed


def _environment(document: dict[str, Any]) -> dict[str, Any]:
    env = document.get("environment", {})
    runtime = env.get("cpu_runtime_details", {})
    return {
        "github_sha": env.get("github_sha"),
        "github_run_id": env.get("github_run_id"),
        "python_version": env.get("python_version"),
        "torch_version": env.get("torch_version"),
        "cpu_model": runtime.get("cpu_model"),
        "torch_cpu_capability": runtime.get("torch_cpu_capability"),
        "aten_cpu_capability_override": runtime.get("aten_cpu_capability_override"),
        "torch_num_threads": env.get("torch_num_threads"),
        "deterministic_algorithms": env.get("deterministic_algorithms"),
        "mkldnn_enabled": env.get("mkldnn_enabled"),
    }


def compare_documents(named_documents: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Report exact parameter-hash and scalar divergence at shared trace checkpoints."""
    if len(named_documents) < 2:
        raise ValueError("at least two named artifacts are required")
    experiments = {doc.get("experiment") for doc in named_documents.values()}
    if len(experiments) != 1 or None in experiments:
        raise ValueError("artifacts must describe the same named experiment")
    commits = {doc.get("environment", {}).get("github_sha") for doc in named_documents.values()}
    if len(commits) != 1 or None in commits:
        raise ValueError("artifacts must come from the same commit SHA")
    indexed = {name: _trace_index(doc) for name, doc in named_documents.items()}
    common_cells = set.intersection(*(set(value) for value in indexed.values()))
    if not common_cells:
        raise ValueError("artifacts have no shared (seed, mode) training traces")
    comparisons = []
    for seed, mode in sorted(common_cells):
        step_sets = [set(indexed[name][(seed, mode)]) for name in named_documents]
        common_steps = sorted(set.intersection(*step_sets))
        if not common_steps:
            continue
        rows = []
        for step in common_steps:
            snapshots = {name: indexed[name][(seed, mode)][step] for name in named_documents}
            losses = [float(item["loss_before_update"]) for item in snapshots.values()]
            gradients = [float(item["gradient_norm_before_clipping"]) for item in snapshots.values()]
            norms = [float(item["parameter_l2_norm_after_update"]) for item in snapshots.values()]
            hashes = [item["parameter_sha256_after_update"] for item in snapshots.values()]
            rows.append({
                "step": step,
                "hashes_equal": len(set(hashes)) == 1,
                "loss_spread": max(losses) - min(losses),
                "gradient_norm_spread": max(gradients) - min(gradients),
                "parameter_l2_norm_spread": max(norms) - min(norms),
                "per_runtime": {
                    name: {
                        "loss_before_update": float(item["loss_before_update"]),
                        "gradient_norm_before_clipping": float(item["gradient_norm_before_clipping"]),
                        "parameter_l2_norm_after_update": float(item["parameter_l2_norm_after_update"]),
                        "parameter_sha256_after_update": item["parameter_sha256_after_update"],
                    }
                    for name, item in snapshots.items()
                },
            })
        comparisons.append({
            "seed": seed,
            "mode": mode,
            "common_steps": common_steps,
            "first_exact_parameter_hash_divergence_step": next(
                (row["step"] for row in rows if not row["hashes_equal"]), None
            ),
            "first_loss_difference_step": next(
                (row["step"] for row in rows if row["loss_spread"] > 0.0), None
            ),
            "max_loss_spread": max(row["loss_spread"] for row in rows),
            "max_gradient_norm_spread": max(row["gradient_norm_spread"] for row in rows),
            "max_parameter_l2_norm_spread": max(row["parameter_l2_norm_spread"] for row in rows),
            "snapshots": rows,
        })
    if not comparisons:
        raise ValueError("artifacts have no shared training trace checkpoints")
    return {
        "schema_version": "adgi-training-trace-comparison-v1",
        "experiment": next(iter(experiments)),
        "github_sha": next(iter(commits)),
        "shared_trace_cell_count": len(comparisons),
        "interpretation": (
            "Exact hashes can diverge before scalar metrics visibly separate. This report is "
            "descriptive only; it does not identify a causal kernel or prove general reproducibility."
        ),
        "runtimes": {name: _environment(doc) for name, doc in named_documents.items()},
        "comparisons": comparisons,
    }


def _parse_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("input must be LABEL=PATH")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("input must be LABEL=PATH")
    return label, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=_parse_input, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    documents = {
        label: json.loads(path.read_text(encoding="utf-8"))
        for label, path in args.input
    }
    rendered = json.dumps(compare_documents(documents), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
