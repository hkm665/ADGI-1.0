"""Run the alpha.70 measurements and write artifacts/alpha70_experiment_report.json.

Everything here is a measurement, not a claim. In particular:

* the capacity curve isolates the slot ceiling;
* masked reconstruction is scored against a unigram control, because a model
  that cannot beat "always guess the most frequent filler" has learned nothing;
* the agreement corpus measures whether the fill distribution *conditions* on
  another slot, which the current per-slot marginal representation cannot do.

Run: python3 scripts/run_alpha70_experiments.py
"""
from __future__ import annotations
import json
from pathlib import Path

from adgi.abstract_patterns import (evaluate_abstract_patterns, induce_abstract_patterns,
                                   parse_with_abstract_patterns, reconstruct_masked,
                                   slot_capacity_curve, unify_slots)
from adgi.component_patterns import (evaluate_component_patterns, induce_component_patterns,
                                     parse_with_component_patterns, reconstruct_masked_component)

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "examples" / "structural_discovery"
OUT = ROOT / "artifacts" / "alpha70_experiment_report.json"

BENCHMARKS = {
    "three_variable": "alpha70_three_variable.json",
    "component_slots": "alpha70_component_slots.json",
    "correlation": "alpha70_correlation.json",
}


def _load(name: str) -> dict:
    return json.loads((BENCH / name).read_text(encoding="utf-8"))


def capacity(name: str, data: dict) -> dict:
    curve = slot_capacity_curve(data, max_slots_values=(1, 2, 3, 4),
                                min_support=2, min_fixed=2, max_window=10)
    return {"benchmark": name, **{k: v for k, v in curve.items() if k != "points"},
            "points": [{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in point.items()} for point in curve["points"]]}


def components(name: str, data: dict) -> dict:
    model = induce_component_patterns(data, min_support=2, max_slot_width=3,
                                      max_slots=4, min_fixed=2, max_window=10)
    report = evaluate_component_patterns(data, model)
    reconstruction = reconstruct_masked_component(data, model)
    return {"benchmark": name, "patterns": len(model["patterns"]),
            "decompositions": [p["decomposition"] for p in model["patterns"]],
            "slot_widths": [p["slot_widths"] for p in model["patterns"]],
            "span_f1": round(report["span_f1"], 4), "exact_match": round(report["exact_match"], 4),
            "decision_statuses": [c["decision_status"] for c in report["cases"]],
            "masked_span_top1": round(reconstruction["top1_accuracy"], 4),
            "masked_span_unigram_top1": round(reconstruction["unigram_top1_accuracy"], 4),
            "masked_span_by_width": reconstruction["by_span_width"]}


def reconstruction(name: str, data: dict) -> dict:
    model = induce_abstract_patterns(data, min_support=2, max_slots=4, min_fixed=2, max_window=10)
    full = reconstruct_masked(data, model)
    holdout_only = reconstruct_masked(data, model, training_rows=False)
    result = {"benchmark": name, "patterns": len(model["patterns"]),
              "all_rows": {k: round(full[k], 4) for k in
                           ("top1_accuracy", "mrr", "unigram_top1_accuracy", "lift_over_unigram",
                            "predictable_positions", "predictable_ratio")},
              "holdout_only": {k: round(holdout_only[k], 4) for k in
                               ("top1_accuracy", "mrr", "unigram_top1_accuracy", "lift_over_unigram",
                                "predictable_positions", "predictable_ratio")}}
    if name == "correlation":
        # Position 2 is the agreement marker: a deterministic function of the
        # subject at position 1. A model with conditional statistics must reach
        # top-1 = 1.0 here. A model with per-slot marginals can only rank by
        # global frequency, so it is capped at the marginal distribution.
        probe = reconstruct_masked(data, model, training_rows=False, only_positions={2})
        result["conditional_probe"] = {
            "position": 2, "role": "agreement marker (determined by subject)",
            "top1_accuracy": round(probe["top1_accuracy"], 4),
            "top3_accuracy": round(probe["top3_accuracy"], 4),
            "unigram_top1_accuracy": round(probe["unigram_top1_accuracy"], 4),
            "conditional_ceiling": 1.0,
            "interpretation": ("top1 below the ceiling means the fill distribution is marginal, "
                               "not conditional: no slot is conditioned on another"),
        }
    return result


def unification(name: str, data: dict) -> dict:
    model = induce_abstract_patterns(data, min_support=2, max_slots=4, min_fixed=2, max_window=10)
    sweep = []
    for threshold in (0.1, 0.3, 0.5, 0.7, 0.9):
        result = unify_slots(model, threshold=threshold)
        sweep.append({"threshold": threshold, "canonical_slots": result["canonical_slots"],
                      "slot_references": result["slot_references"],
                      "compression_ratio": round(result["compression_ratio"], 4),
                      "over_merge_risk": result["over_merge_risk"],
                      "merges": len(result["merges"])})
    return {"benchmark": name, "sweep": sweep}


def main() -> None:
    report = {"schema_version": 1, "method": "alpha.70 measurements",
              "claim_scope": ("bounded component-slot induction over synthetic corpora; "
                              "no claim about recursion, real language, or semantic equivalence"),
              "capacity_curves": [], "component_models": [], "masked_reconstruction": [],
              "slot_unification": []}
    for name, filename in BENCHMARKS.items():
        data = _load(filename)
        report["capacity_curves"].append(capacity(name, data))
        report["component_models"].append(components(name, data))
        report["masked_reconstruction"].append(reconstruction(name, data))
        report["slot_unification"].append(unification(name, data))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for curve in report["capacity_curves"]:
        print(f"  {curve['benchmark']:<18} first_exact_max_slots={curve['first_exact_max_slots']}")
    for component in report["component_models"]:
        print(f"  {component['benchmark']:<18} component F1={component['span_f1']} "
              f"exact={component['exact_match']} decompositions={component['decompositions']}")
    for recon in report["masked_reconstruction"]:
        print(f"  {recon['benchmark']:<18} holdout top1={recon['holdout_only']['top1_accuracy']} "
              f"uni={recon['holdout_only']['unigram_top1_accuracy']}")
    probe = next((r["conditional_probe"] for r in report["masked_reconstruction"]
                  if "conditional_probe" in r), None)
    if probe:
        print(f"  conditional probe  top1={probe['top1_accuracy']} top3={probe['top3_accuracy']} "
              f"ceiling={probe['conditional_ceiling']}")


if __name__ == "__main__":
    main()