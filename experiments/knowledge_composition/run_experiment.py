"""Run the isolated ADGI knowledge-composition transfer experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.semantic_composition import evaluate_binary_connective  # noqa: E402


def _revision() -> str | None:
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
    report = evaluate_binary_connective(dataset)
    holdout = report["holdout"]
    passed = int(holdout["passed_count"])
    total = int(holdout["case_count"])
    result = {
        "experiment": "opaque_binary_connective_transfer",
        "status": report["status"],
        "source_revision": _revision(),
        "dataset": str(dataset_path.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "training_example_count": len(dataset["training"]),
        "holdout_case_count": total,
        "holdout_passed_count": passed,
        "holdout_accuracy": passed / total if total else 0.0,
        "induced_connective": report["model"].get("connective"),
        "per_case": holdout["cases"],
        "assurance": (
            "Bounded truth-functional induction with externally supplied "
            "component truth values; not general language understanding "
            "or real-world truth verification."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if report["status"] != "passed" or passed != total:
        raise RuntimeError(
            f"Experiment failed: {passed}/{total} holdout cases passed; "
            f"report written to {output_path}"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "experiments/knowledge_composition/datasets/opaque_connective_transfer.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/knowledge_composition/opaque_connective_transfer.json",
    )
    args = parser.parse_args()
    result = run(args.dataset, args.output)
    print(json.dumps({
        "status": result["status"],
        "holdout": f'{result["holdout_passed_count"]}/{result["holdout_case_count"]}',
        "dataset_sha256": result["dataset_sha256"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
