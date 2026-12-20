"""Stress-test connective induction under incomplete and conflicting evidence."""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.semantic_composition import induce_binary_connective  # noqa: E402


def revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(dataset_path: Path, output_path: Path) -> dict:
    raw = dataset_path.read_bytes()
    dataset = json.loads(raw.decode("utf-8"))
    rows = dataset["training"]
    if len(rows) != 4:
        raise ValueError("This controlled stress test expects exactly four canonical truth-table rows")

    subset_results = []
    for size in range(1, 5):
        for indexes in itertools.combinations(range(4), size):
            trial = {**dataset, "training": [rows[i] for i in indexes]}
            model = induce_binary_connective(trial)
            expected = "connective_induced" if size == 4 else "connective_unidentified"
            subset_results.append({
                "observed_rows": list(indexes),
                "observation_count": size,
                "status": model["status"],
                "expected_status": expected,
                "passed": model["status"] == expected,
            })

    conflict_results = []
    for index, row in enumerate(rows):
        contradictory = dict(row)
        contradictory["result_truth"] = not row["result_truth"]
        trial = {**dataset, "training": rows + [contradictory]}
        model = induce_binary_connective(trial)
        conflict_results.append({
            "contradicted_row": index,
            "status": model["status"],
            "candidate_count": model["candidate_count"],
            "passed": model["status"] == "connective_unidentified"
                       and model["connective"] is None,
        })

    # Repeating a consistent observation must not change the induced rule.
    duplicate_trial = {**dataset, "training": rows + [dict(rows[0])]}
    duplicate_model = induce_binary_connective(duplicate_trial)
    duplicate_ok = duplicate_model["status"] == "connective_induced"

    checks = subset_results + conflict_results
    passed = sum(item["passed"] for item in checks) + int(duplicate_ok)
    total = len(checks) + 1
    result = {
        "experiment": "connective_evidence_sufficiency_and_conflict",
        "status": "passed" if passed == total else "failed",
        "source_revision": revision(),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "subset_trials": len(subset_results),
        "subset_passed": sum(x["passed"] for x in subset_results),
        "conflict_trials": len(conflict_results),
        "conflict_passed": sum(x["passed"] for x in conflict_results),
        "consistent_duplicate_passed": duplicate_ok,
        "passed_checks": passed,
        "total_checks": total,
        "subset_results": subset_results,
        "conflict_results": conflict_results,
        "interpretation": (
            "For this implementation, every proper subset of the four distinct "
            "Boolean input pairs is insufficient for unique induction; the complete "
            "table induces the rule. Any directly contradictory duplicate observation "
            "blocks induction. A consistent duplicate does not block induction."
        ),
        "assurance_boundary": (
            "Finite exhaustive check over subsets and single-row contradictions "
            "of one synthetic four-row truth table. It is not a proof of robust "
            "learning under noisy, large-scale, natural-language, or world-grounded data."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result["status"] != "passed":
        raise RuntimeError(f"Evidence sufficiency experiment failed: {passed}/{total}")
    return result


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=ROOT / "experiments/knowledge_composition/datasets/opaque_connective_transfer.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "artifacts/knowledge_composition/evidence_sufficiency.json",
    )
    args = parser.parse_args()
    result = run(args.dataset, args.output)
    print(json.dumps({
        "status": result["status"],
        "subsets": f'{result["subset_passed"]}/{result["subset_trials"]}',
        "contradictions": f'{result["conflict_passed"]}/{result["conflict_trials"]}',
        "consistent_duplicate": result["consistent_duplicate_passed"],
        "checks": f'{result["passed_checks"]}/{result["total_checks"]}',
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
