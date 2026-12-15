"""Run the alpha.72 measurements and write artifacts/alpha72_experiment_report.json.

Run: python3 scripts/run_alpha72_experiments.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adgi.abstract_patterns import (  # noqa: E402
    evaluate_abstract_patterns,
    induce_abstract_patterns,
    reconstruct_masked,
)
from adgi.recursive_patterns import (  # noqa: E402
    catalan,
    evaluate_recursive,
    induce_recursive_grammar,
)
from adgi.transfer import per_position, transfer_ledger  # noqa: E402

EX = ROOT / "examples" / "structural_discovery"
OUT = ROOT / "artifacts" / "alpha72_experiment_report.json"


def _load(name):
    return json.loads((EX / name).read_text())


def cross_generator():
    src = _load("alpha72_gen_a.json")
    model = induce_abstract_patterns(src, min_support=5, max_slots=4, min_fixed=2, max_window=9)
    targets = {
        "gen_a (in-domain)": src,
        "b1_reordered (same lexicon, new order)": _load("alpha72_gen_b1_reordered.json"),
        "b2_disjoint (new lexicon, new order)": _load("alpha72_gen_b2_disjoint.json"),
        "b3_newcontent (same frame, unseen content)": _load("alpha72_gen_b3_newcontent.json"),
    }
    ledger = transfer_ledger(model, targets)
    # the in-domain ceiling for B3: same corpus, model induced on itself
    b3 = targets["b3_newcontent (same frame, unseen content)"]
    own = induce_abstract_patterns(b3, min_support=5, max_slots=4, min_fixed=2, max_window=9)
    own_row = transfer_ledger(own, {"b3 in-domain ceiling": b3})["rows"][0]
    return {
        "source_patterns": [
            {"id": p["id"], "width": p["width"], "slots": p["slot_positions"], "support": p["support"]}
            for p in model["patterns"]
        ],
        "ledger": ledger["rows"],
        "b3_in_domain_ceiling": own_row,
        "b3_per_position": per_position(model, b3, (1, 2, 5)),
        "a_per_position": per_position(model, src, (1, 2, 5)),
        "interpretation": ledger["interpretation"],
    }


def recursion():
    out = {}
    for direction in ("right", "left"):
        data = _load(f"alpha72_nested_{direction}.json")
        grammar = induce_recursive_grammar(data)
        sweep = {}
        for depth in (1, 2, 3, 4, 5):
            row = {}
            for strategy in ("right", "left"):
                r = evaluate_recursive(data, grammar, max_depth=depth, strategy=strategy)
                row[strategy] = {"gold_in_parse_set": r["gold_in_parse_set"],
                                 "canonical_match": r["canonical_match"]}
            sweep[str(depth)] = row
        by_depth = evaluate_recursive(data, grammar, max_depth=4, strategy="right")["by_depth"]
        out[direction] = {"grammar": grammar, "depth_sweep": sweep, "by_gold_depth": by_depth}
    out["catalan"] = {str(n): catalan(n) for n in range(1, 9)}
    return out


def slot_ceiling():
    out = {}
    five = _load("alpha72_five_variable.json")
    rows = []
    for ceiling in (3, 4, 5, None):
        model = induce_abstract_patterns(five, min_support=3, max_slots=ceiling,
                                         min_fixed=2, max_window=9)
        metrics = evaluate_abstract_patterns(five, model)
        rows.append({"max_slots": ceiling, "patterns": len(model["patterns"]),
                     "span_f1": round(metrics["span_f1"], 4),
                     "exact_match": round(metrics["exact_match"], 4),
                     "max_slots_used": max((len(p["slot_positions"]) for p in model["patterns"]), default=0)})
    out["five_variable"] = rows

    scale = _load("alpha71_agreement_scale.json")
    rows = []
    for ceiling in (1, 2, 3, 4, None):
        model = induce_abstract_patterns(scale, min_support=5, max_slots=ceiling,
                                         min_fixed=2, max_window=9)
        cond = reconstruct_masked(scale, model, training_rows=False, use_context=True,
                                  only_positions={2})
        marg = reconstruct_masked(scale, model, training_rows=False, use_context=False,
                                  only_positions={2})
        rows.append({"max_slots": ceiling, "patterns": len(model["patterns"]),
                     "marker_marginal_top1": round(marg["top1_accuracy"], 4),
                     "marker_conditional_top1": round(cond["top1_accuracy"], 4)})
    out["agreement_scale"] = rows
    return out


def main():
    report = {
        "schema_version": 1,
        "method": "alpha.72 measurements",
        "generated_by": "scripts/run_alpha72_experiments.py",
        "cross_generator": cross_generator(),
        "recursion": recursion(),
        "slot_ceiling": slot_ceiling(),
        "limitations": [
            "All four cross-generator corpora are synthetic and share one abstract structure "
            "(subject, agreement marker, object). Sharing the structure is what makes the 0.0 a "
            "transfer failure rather than a broken benchmark.",
            "Span F1 is positional, so it can be 1.0 while every predicted word is wrong. The "
            "ledger therefore always prints reconstruction top-1 next to it.",
            "The recursive grammar is read off an induced flat pattern; it is not learned as a "
            "grammar. Depth is a hard parameter, and ambiguity (Catalan many parses) is not "
            "resolved by structure.",
            "The tie-break between bracketings is a named convention (right or left), not a "
            "learned preference. Both are reported.",
            "Removing the max_slots cap changes nothing on corpora that need three slots; it only "
            "matters when the data needs more, which is what the five-variable corpus shows.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "wrote": str(OUT.relative_to(ROOT)),
        "transfer": [{r["dataset"]: [r["span_f1"], r["conditional_top1"]]}
                     for r in report["cross_generator"]["ledger"]],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()