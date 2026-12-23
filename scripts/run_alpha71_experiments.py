"""Run the alpha.71 measurements and write artifacts/alpha71_experiment_report.json.

Run: python3 scripts/run_alpha71_experiments.py
"""
from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adgi.abstract_patterns import (  # noqa: E402
    _compute_fingerprint,
    evaluate_abstract_patterns,
    induce_abstract_patterns,
    reconstruct_masked,
    unify_slots,
)
from adgi.component_patterns import induce_component_patterns  # noqa: E402

EX = ROOT / "examples" / "structural_discovery"
OUT = ROOT / "artifacts" / "alpha71_experiment_report.json"

LEGACY = {
    "alpha68_variable_slots": ("alpha68_variable_slots.json", 2, 3),
    "alpha69_composed_slots": ("alpha69_composed_slots.json", 2, 3),
    "alpha70_three_variable": ("alpha70_three_variable.json", 2, 3),
    "alpha70_component_slots": ("alpha70_component_slots.json", 2, 3),
    "alpha70_correlation": ("alpha70_correlation.json", 2, 4),
}


def _load(name):
    return json.loads((EX / name).read_text())


def _coverage_violations(model):
    """Count patterns whose every instance is already a fragment of another pattern."""
    spans = []
    for p in model["patterns"]:
        insts = {tuple(i) for i in p["instances"]}
        frags = set(insts)
        for inst in insts:
            for w in range(1, len(inst)):
                for i in range(len(inst) - w + 1):
                    frags.add(tuple(inst[i:i + w]))
        spans.append((p["id"], p["width"], insts, frags))
    bad = []
    for pid, width, insts, _ in spans:
        others = [s for s in spans if s[0] != pid and s[1] > width]
        if not others:
            continue
        union = set().union(*[s[3] for s in others])
        if insts and insts.issubset(union):
            bad.append(pid)
    return bad


def measure_legacy():
    out = {}
    for key, (name, min_support, max_slots) in LEGACY.items():
        data = _load(name)
        model = induce_abstract_patterns(data, min_support=min_support,
                                         max_slots=max_slots, min_fixed=2, max_window=10)
        metrics = evaluate_abstract_patterns(data, model)
        out[key] = {
            "pattern_count": len(model["patterns"]),
            "span_f1": round(metrics["span_f1"], 4),
            "exact_match": round(metrics["exact_match"], 4),
        }
    return out


def measure_scale():
    data = _load("alpha71_agreement_scale.json")
    t0 = time.time()
    model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
    elapsed = time.time() - t0
    per_position = {}
    for pos, label in ((1, "subject"), (2, "agreement_marker"), (4, "object")):
        row = {"label": label}
        for flag in (False, True):
            r = reconstruct_masked(data, model, training_rows=False, use_context=flag,
                                   only_positions={pos})
            row["marginal_top1" if not flag else "conditional_top1"] = round(r["top1_accuracy"], 4)
            row["positions"] = r["predictable_positions"]
        per_position[str(pos)] = row
    overall = {}
    for flag in (False, True):
        r = reconstruct_masked(data, model, training_rows=False, use_context=flag)
        overall["marginal" if not flag else "conditional"] = {
            "top1": round(r["top1_accuracy"], 4),
            "top3": round(r["top3_accuracy"], 4),
            "unigram_top1": round(r["unigram_top1_accuracy"], 4),
        }
    return {
        "train_rows": len(data["training"]),
        "holdout_rows": len(data["holdout"]),
        "pattern_count": len(model["patterns"]),
        "patterns": [
            {"id": p["id"], "width": p["width"], "slots": p["slot_positions"],
             "support": p["support"],
             "distinct_fillers": {k: len(v) for k, v in p["slot_fill_counts"].items()}}
            for p in model["patterns"]
        ],
        "coverage_violations": _coverage_violations(model),
        "induce_seconds": round(elapsed, 3),
        "per_position": per_position,
        "overall": overall,
    }


def measure_fingerprint():
    data = _load("alpha71_agreement_scale.json")
    base = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
    prints = {_compute_fingerprint(base)}
    rng = random.Random(11)
    for _ in range(10):
        shuffled = copy.deepcopy(data)
        rng.shuffle(shuffled["training"])
        prints.add(_compute_fingerprint(
            induce_abstract_patterns(shuffled, min_support=5, max_slots=4, min_fixed=2, max_window=9)))
    return {"shuffles": 10, "distinct_fingerprints": len(prints)}


def measure_unify():
    data = _load("alpha71_agreement_scale.json")
    model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
    strict = unify_slots(model, threshold=0.5, require_shared_anchor=True)
    loose = unify_slots(model, threshold=0.5, require_shared_anchor=False)
    return {
        "strict": {"canonical_slots": strict["canonical_slots"],
                   "pairs_total": strict["pairs_total"],
                   "pairs_rejected": strict["pairs_rejected"],
                   "risk": strict.get("over_merge_risk")},
        "loose": {"canonical_slots": loose["canonical_slots"],
                  "pairs_rejected": loose["pairs_rejected"],
                  "risk": loose.get("over_merge_risk")},
        "decisions": [e["decision"] for e in strict["evidence"]],
    }


def measure_components():
    out = {}
    for name in ("alpha70_component_slots.json", "alpha70_three_variable.json"):
        data = _load(name)
        model = induce_component_patterns(data, max_slot_width=3)
        patterns = model["patterns"] if isinstance(model, dict) else model
        out[name] = [{"id": p.get("id"), "mode": p.get("mode"),
                      "coverage": round(p.get("coverage", 0.0), 3),
                      "mean_slot_entropy": round(p.get("mean_slot_entropy", 0.0), 3),
                      "holds": p.get("holds") or p.get("decomposition")}
                     for p in patterns]
    return out


def main():
    report = {
        "schema_version": 1,
        "method": "alpha.71 measurements",
        "generated_by": "scripts/run_alpha71_experiments.py",
        "legacy_regression": measure_legacy(),
        "scale": measure_scale(),
        "fingerprint": measure_fingerprint(),
        "slot_identity": measure_unify(),
        "component_decomposition": measure_components(),
        "limitations": [
            "The 1,140/60 corpus is synthetic, with two surface templates and a deterministic "
            "agreement rule. It is a scale test, not natural language.",
            "The conditional gain comes from a table over already-induced slots. It is not "
            "attention and it does not generalise to a generator never seen in training.",
            "Every gain here is within one generator family; cross-generator transfer is untested.",
            "The object position shows no conditional gain (0.500 vs 0.500), which is the "
            "expected control: conditioning only helps where the dependence exists.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"wrote": str(OUT.relative_to(ROOT)),
                      "scale_patterns": report["scale"]["pattern_count"],
                      "scale_marker": report["scale"]["per_position"]["2"],
                      "coverage_violations": report["scale"]["coverage_violations"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()