"""Build a deterministic compositional-structure benchmark.

Training exposes only raw token sequences. Heldout gold spans are generated
separately and are never passed to the induction function.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHRASES = [
    ["ka", "mi", "zu", "lo"],
    ["pa", "ne", "so", "tu"],
    ["vi", "xo", "re", "du"],
    ["ga", "fi", "mu", "se"],
    ["ta", "ko", "li", "wa"],
    ["be", "ra", "no", "qi"],
]


def main():
    training = []
    for i, phrase in enumerate(PHRASES):
        for repeat in range(4):
            training.append({"id": f"tr-{i+1:02d}-{repeat+1}",
                             "tokens": [f"L{i}-{repeat}", *phrase, f"R{i}-{repeat}"]})
    # 26 heldout pairings of known chunks. None of the full sequences occurs
    # in training; every constituent phrase is learned from raw repetition.
    pairs = [(i, j) for i in range(6) for j in range(6) if i != j][:26]
    holdout = []
    for k, (i, j) in enumerate(pairs, 1):
        tokens = PHRASES[i] + ["JOIN"] + PHRASES[j]
        gold = [
            {"id": "p1", "parent_id": None, "start": 0, "end": 4},
            {"id": "p1a", "parent_id": "p1", "start": 0, "end": 3},
            {"id": "p1b", "parent_id": "p1a", "start": 0, "end": 2},
            {"id": "p2", "parent_id": None, "start": 5, "end": 9},
            {"id": "p2a", "parent_id": "p2", "start": 5, "end": 8},
            {"id": "p2b", "parent_id": "p2a", "start": 5, "end": 7},
        ]
        holdout.append({"id": f"heldout-composition-{k:02d}", "tokens": tokens,
                        "gold_spans": [{"start": n["start"], "end": n["end"]} for n in gold],
                        "gold_nodes": gold, "composition": [i, j]})
    dataset = {"schema_version": 1,
               "provenance": "deterministic synthetic compositional benchmark; six reusable four-token chunks; training has unique context sentinels; heldout uses unseen chunk pairings",
               "training": training, "holdout": holdout,
               "training_gold_available": False,
               "holdout_gold_access": "evaluation_only; never passed to induce_repair_grammar",
               "limits": ["Tests recombination of repeated surface chunks, not semantic interpretation.",
                          "Opaque tokens avoid claiming Chinese language coverage.",
                          "A successful result does not establish arbitrary grammar induction."]}
    out = ROOT / "examples" / "structural_discovery" / "alpha67_compositional_benchmark.json"
    out.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)

if __name__ == "__main__": main()
