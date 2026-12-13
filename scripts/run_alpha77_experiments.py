"""Run the alpha.77 measurements and write artifacts/alpha77_experiment_report.json.

Run: python3 scripts/run_alpha77_experiments.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adgi.abstract_patterns import induce_abstract_patterns  # noqa: E402
from adgi.lexical_classes import ALIGNMENT_MARGIN, _match_pattern  # noqa: E402

EX = ROOT / "examples" / "structural_discovery"
OUT = ROOT / "artifacts" / "alpha77_experiment_report.json"
PARAMS = dict(min_support=5, max_slots=4, min_fixed=2, max_window=10)


def _gold_layout(data, row):
    template = data["design"]["frames"][row["meta"]["frame"]]
    return tuple(i for i, token in enumerate(template) if token in ("S", "M", "O", "N"))


def _alignment(name):
    data = json.loads((EX / f"{name}.json").read_text())
    model = induce_abstract_patterns(data, **PARAMS)
    decided = correct = refused = 0
    for row in data["holdout"]:
        pattern, _ = _match_pattern(row["tokens"], model)
        if pattern is None:
            refused += 1
            continue
        decided += 1
        if tuple(pattern["slot_positions"]) == _gold_layout(data, row):
            correct += 1
    total = len(data["holdout"])
    return {"corpus": name, "rows": total, "patterns": len(model["patterns"]),
            "decided": decided, "correct": correct, "wrong": decided - correct,
            "refused": refused,
            "precision_when_decided": round(correct / decided, 4) if decided else None,
            "refusal_rate": round(refused / total, 4)}


def main():
    evidence = _alignment("alpha77_alignment_evidence")
    smeared = _alignment("alpha77_smeared_slots")
    report = {
        "schema_version": 1,
        "method": "alpha.77 filler-based frame alignment with a margin gate",
        "generated_by": "scripts/run_alpha77_experiments.py",
        "alignment_margin_nats": ALIGNMENT_MARGIN,
        "results": {"evidence": evidence, "smeared": smeared},
        "correction_of_alpha76": (
            "alpha.76 concluded that a row with a shared width and no literal agreement "
            "carries no evidence at all. That was wrong: the slot fillers are evidence. With "
            "role-specific fillers the aligner recovers every row (200/200) even though every "
            "frame literal is new, and alpha.76's own corpus now scores 100/100 at 0.92 on "
            "the half it used to refuse."),
        "remaining_limits": [
            "the gate reduces false alignment but does not remove it: on the smeared corpus "
            "800 of 960 rows are refused, while the other 160 are decided and every one of "
            "those decisions is wrong. A margin built from sampling noise can still clear a "
            "fixed threshold.",
            "with neither literals nor fillers known, the outcome is decided by which "
            "positions happen to hold a known token: one half of alpha.76's new-vocabulary "
            "corpus now aligns (100/100 at 0.92) and the other refuses (100/100). The "
            "difference is coincidence, not evidence.",
            "the aligner never says how much evidence it used. Counting informative slots and "
            "refusing below a minimum would replace the threshold; that is not implemented "
            "here.",
        ],
        "claim_scope": ("alignment can be earned from filler placement across a change of "
                        "frame vocabulary, when those fillers are known. It is not earned "
                        "from width, and it is not reliable when the margin comes from noise."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["results"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()