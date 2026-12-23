"""Run the alpha.74 measurements and write artifacts/alpha74_experiment_report.json.

Run: python3 scripts/run_alpha74_experiments.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adgi.abstract_patterns import induce_abstract_patterns  # noqa: E402
from adgi.lexical_classes import (  # noqa: E402
    evaluate_joint_transfer,
    induce_joint_fill_classes,
)

EX = ROOT / "examples" / "structural_discovery"
OUT = ROOT / "artifacts" / "alpha74_experiment_report.json"
PARAMS = dict(min_support=5, max_slots=4, min_fixed=2, max_window=10)


def _load(name):
    return json.loads((EX / name).read_text())


def dims_comparison(data, model):
    rows = []
    for dims in (("frame",), ("anchor",), ("frame", "anchor")):
        induction = induce_joint_fill_classes(model, word_ordinal=2, dims=dims)
        transfer = evaluate_joint_transfer(data["holdout"], model, word_ordinal=2,
                                           target_ordinal=3, dims=dims)
        rows.append({
            "dims": list(dims),
            "distinct_support_sets": induction["distinct_support_sets"],
            "classifiable": induction["classifiable"],
            "class_count": induction["class_count"],
            "class_sizes": sorted(len(v) for v in induction["classes"].values()),
            "accuracy": transfer.get("budgets", {}).get("all", {}).get("accuracy"),
            "unigram": transfer.get("unigram_accuracy"),
            "fallback": transfer.get("budgets", {}).get("all", {}).get("fallback"),
        })
    return rows


def learning_curve(data):
    """How much training data the joint classes need before they exist at all."""
    out = []
    training = data["training"]
    for size in (40, 80, 120, 160, len(training)):
        subset = copy.deepcopy(data)
        subset["training"] = training[:size]
        model = induce_abstract_patterns(subset, **PARAMS)
        induction = induce_joint_fill_classes(model, word_ordinal=2, dims=("frame", "anchor"))
        transfer = evaluate_joint_transfer(data["holdout"], model, word_ordinal=2,
                                           target_ordinal=3)
        out.append({
            "train_rows": size,
            "patterns": len(model["patterns"]),
            "classifiable": induction["classifiable"],
            "class_count": induction["class_count"],
            "class_sizes": sorted(len(v) for v in induction["classes"].values()),
            "accuracy": transfer.get("budgets", {}).get("all", {}).get("accuracy"),
            "unigram": transfer.get("unigram_accuracy"),
        })
    return out


def main():
    data = _load("alpha74_joint_anchors.json")
    model = induce_abstract_patterns(data, **PARAMS)
    joint = evaluate_joint_transfer(data["holdout"], model, word_ordinal=2, target_ordinal=3)
    report = {
        "schema_version": 1,
        "method": "alpha.74 measurements",
        "generated_by": "scripts/run_alpha74_experiments.py",
        "corpus": {"train": len(data["training"]), "holdout": len(data["holdout"]),
                   "frames": 2, "subject_classes": 2,
                   "marker_noise_percent": data["design"]["marker_noise_percent"]},
        "patterns": [{"id": p["id"], "slots": p["slot_positions"], "support": p["support"]}
                     for p in model["patterns"]],
        "dims_comparison": dims_comparison(data, model),
        "joint_transfer": joint,
        "learning_curve": learning_curve(data),
        "ceiling": 1.0 - data["design"]["marker_noise_percent"] / 100.0,
        "interpretation": ("the object class exists only as an interaction: each dimension alone "
                           "projects every object onto the same support set, so no classes are "
                           "induced, while the pair separates them cleanly. The gain is real but it "
                           "is a gain in how the table is keyed, not in what the system represents."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "wrote": str(OUT.relative_to(ROOT)),
        "dims": [{"+".join(r["dims"]): [r["classifiable"], r["class_count"], r["accuracy"]]}
                 for r in report["dims_comparison"]],
        "joint_accuracy_by_evidence": {k: v["accuracy"] for k, v in joint["budgets"].items()},
        "unigram": joint["unigram_accuracy"],
        "learning_curve": [(r["train_rows"], r["classifiable"], r["accuracy"])
                           for r in report["learning_curve"]],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()