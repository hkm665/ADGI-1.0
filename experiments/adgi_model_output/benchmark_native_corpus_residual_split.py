"""Compare hash baseline with weighted count/byte residual allocation on synthetic groups.

The benchmark is synthetic engineering evidence, not a claim about private corpora.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from adgi.native_corpus_residual_split import assign_components_residual_aware


def _component_digest(index: int, document_count: int) -> str:
    digest = hashlib.sha256()
    for offset in range(document_count):
        document_id = f"synthetic-{index:08d}-{offset:08d}".encode("utf-8")
        digest.update(len(document_id).to_bytes(8, "big"))
        digest.update(document_id)
    return digest.hexdigest()


def _fixtures():
    balanced = [10] * 1000
    long_tail = [1200, 600, 300, 150, 75, 40, 20, 10] + [1] * 597
    giant = [5000] + [2] * 47_500
    return {"balanced": balanced, "long_tail": long_tail, "giant_5pct": giant}


def _metrics(components, assignments, fractions):
    total_docs = sum(item["document_count"] for item in components)
    total_bytes = sum(item["byte_count"] for item in components)
    actual_docs = {name: 0 for name in fractions}
    actual_bytes = {name: 0 for name in fractions}
    for item in components:
        split = assignments[item["component_id"]]
        actual_docs[split] += item["document_count"]
        actual_bytes[split] += item["byte_count"]
    target_docs = {name: total_docs * fraction for name, fraction in fractions.items()}
    target_bytes = {name: total_bytes * fraction for name, fraction in fractions.items()}
    doc_residual = {name: actual_docs[name] - target_docs[name] for name in fractions}
    byte_residual = {name: actual_bytes[name] - target_bytes[name] for name in fractions}
    return {
        "actual_documents": actual_docs,
        "target_documents": target_docs,
        "document_residual": doc_residual,
        "max_abs_document_residual_fraction": max(abs(v) for v in doc_residual.values()) / total_docs,
        "actual_bytes": actual_bytes,
        "target_bytes": target_bytes,
        "byte_residual": byte_residual,
        "max_abs_byte_residual_fraction": max(abs(v) for v in byte_residual.values()) / total_bytes,
    }


def run_comparison():
    fractions = {"train": 0.8, "validation": 0.1, "test": 0.1}
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    reports = {}
    for scenario, sizes in _fixtures().items():
        components = []
        for index, count in enumerate(sizes):
            # Deterministic heterogeneous payload sizes expose count/byte trade-offs.
            mean_record_bytes = 180 + ((index * 37) % 521)
            components.append({
                "component_id": _component_digest(index, count),
                "document_count": count,
                "byte_count": count * mean_record_bytes,
            })
        hash_assignments = {}
        for item in components:
            bucket = int.from_bytes(bytes.fromhex(item["component_id"])[:8], "big") % 10_000
            hash_assignments[item["component_id"]] = (
                "train" if bucket < 8000 else "validation" if bucket < 9000 else "test"
            )
        weighted_results = {}
        for weight in weights:
            result = assign_components_residual_aware(
                components, byte_balance_weight=weight
            )
            weighted_results[str(weight)] = {
                "algorithm": result["algorithm"],
                "byte_balance_weight": weight,
                "metrics": _metrics(components, result["component_assignments"], fractions),
            }
        reports[scenario] = {
            "component_count": len(components),
            "total_documents": sum(item["document_count"] for item in components),
            "total_bytes": sum(item["byte_count"] for item in components),
            "hash_baseline": _metrics(components, hash_assignments, fractions),
            "weighted_residual_strategies": weighted_results,
            "largest_component_documents": max(sizes),
        }
    return {
        "schema": "adgi-native-corpus-multidimensional-residual-comparison-v2",
        "input_kind": "synthetic_only",
        "split_fractions": fractions,
        "byte_balance_weights": list(weights),
        "scenarios": reports,
        "adoption_status": "NOT_ADOPTED",
        "limitations": [
            "byte sizes are synthetic estimates rather than production measurements",
            "weighted greedy assignment is deterministic but not globally optimal",
            "normalized objective weights do not guarantee acceptable worst-partition bounds",
            "synthetic distributions do not establish real-corpus performance",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = run_comparison()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
