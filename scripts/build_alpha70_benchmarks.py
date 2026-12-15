"""Generate the alpha.70 benchmarks deterministically.

Three separate datasets, because they answer three different questions:

* ``alpha70_three_variable.json``    -- does the slot ceiling truncate the corpus?
* ``alpha70_component_slots.json``   -- can a multi-token constituent be one slot?
* ``alpha70_correlation.json``       -- can the fill distribution *condition* on
                                        another slot, or is it only marginal?

Run: python3 scripts/build_alpha70_benchmarks.py
"""
from __future__ import annotations
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "structural_discovery"


def _write(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {name} ({len(payload['training'])} train / {len(payload['holdout'])} holdout)")


def three_variable() -> dict:
    """Subject, agreement marker and object all vary: three slots are needed."""
    subjects = ["nara", "beko"]
    markers = ["mi", "pa"]
    objects = ["loki", "pema"]
    combos = list(product(subjects, markers, objects))
    held_out = [("beko", "pa", "loki"), ("nara", "mi", "pema")]
    train_combos = [c for c in combos if c not in held_out]
    rows = []
    for index, (s, m, o) in enumerate(train_combos):
        rows.append({"id": f"tr-{index + 1:02d}", "tokens": ["ka", s, m, "JOIN", "zu", o, "lo"],
                     "combination": [s, m, o]})
    # Two combinations are withheld so that a pattern fixing two of the three
    # varying positions cannot simply memorise the holdout.
    holdout = []
    for index, (s, m, o) in enumerate(held_out):
        holdout.append({"id": f"ho-{index + 1:02d}", "tokens": ["ka", s, m, "JOIN", "zu", o, "lo"],
                        "gold_spans": [{"start": 0, "end": 7},
                                       {"start": 1, "end": 2, "kind": "slot"},
                                       {"start": 2, "end": 3, "kind": "slot"},
                                       {"start": 5, "end": 6, "kind": "slot"}]})
    return {"schema_version": 1,
            "provenance": "alpha.70 benchmark: more varying positions than the alpha.69 ceiling allows",
            "design": "3 independent varying positions per sentence; gold declares 3 slot spans",
            "training": rows, "holdout": holdout,
            "annotation_policy": "gold spans are evaluation-only; induction consumes ids and tokens"}


def component_slots() -> dict:
    """Fillers have *different token counts*: ``the nara`` (2) vs ``beko`` (1).

    This is the case a fixed slot count cannot represent at all: the same
    structural position occupies two tokens in one sentence and one in another.
    A one-token slot model has to split the two-token filler into two slots,
    which makes the sentence one token longer than its sibling and breaks the
    shared pattern.
    """
    fillers = [["the", "nara"], ["the", "beko"], ["a", "nara"], ["a", "beko"],
               ["nara"], ["beko"], ["quill"], ["zorp"]]
    objects = ["loki", "pema"]
    combos = [(f, o) for f in fillers for o in objects]
    held_out = [(['beko'], 'pema'), (['the', 'quill'], 'loki')]
    rows = []
    for index, (f, o) in enumerate([c for c in combos if c not in held_out]):
        rows.append({"id": f"tr-{index + 1:02d}",
                     "tokens": list(f) + ["mi", "JOIN", "zu", o, "lo"],
                     "combination": [" ".join(f), o]})
    holdout = []
    for index, (f, o) in enumerate(held_out):
        tokens = list(f) + ["mi", "JOIN", "zu", o, "lo"]
        start = len(f) + 3
        holdout.append({"id": f"ho-{index + 1:02d}", "tokens": tokens,
                        "gold_spans": [{"start": 0, "end": len(tokens)},
                                       {"start": 0, "end": len(f), "kind": "slot"},
                                       {"start": start, "end": start + 1, "kind": "slot"}],
                        "pair_class": "unseen_component_and_object"})
    return {"schema_version": 1,
            "provenance": "alpha.70 benchmark: component slots of unequal token length",
            "design": ("fillers are 'the nara' / 'beko' -- the same position occupies 2 or 1 tokens, "
                       "so no fixed slot count can represent the corpus"),
            "training": rows, "holdout": holdout,
            "annotation_policy": "gold spans are evaluation-only; induction consumes ids and tokens"}


def correlation() -> dict:
    """Two slots that are *not* independent: a marker agrees with the subject.

    Nothing in the model conditions one slot on another, so this set exists to
    measure that: if reconstruction on the marker cannot beat the marginal
    unigram, the representation has no conditional statistics.
    """
    noun_class = {"nara": "a", "beko": "a", "quill": "b", "zorp": "b"}
    marker = {"a": "mi", "b": "mu"}
    objects = ["loki", "pema", "tavi"]
    combos = [(n, o) for n in noun_class for o in objects]
    rows = []
    for index, (n, o) in enumerate(combos):
        rows.append({"id": f"tr-{index + 1:02d}",
                     "tokens": ["ka", n, marker[noun_class[n]], "JOIN", "zu", o, "lo"],
                     "agreement": f"{n}:{marker[noun_class[n]]}"})
    holdout = []
    for index, (n, o) in enumerate([("quill", "loki"), ("zorp", "pema")]):
        holdout.append({"id": f"ho-{index + 1:02d}",
                        "tokens": ["ka", n, marker[noun_class[n]], "JOIN", "zu", o, "lo"],
                        "gold_spans": [{"start": 0, "end": 7},
                                       {"start": 1, "end": 2, "kind": "slot"},
                                       {"start": 2, "end": 3, "kind": "slot"},
                                       {"start": 5, "end": 6, "kind": "slot"}],
                        "agreement": f"{n}:{marker[noun_class[n]]}"})
    return {"schema_version": 1,
            "provenance": "alpha.70 benchmark: marker agrees with subject, so slots are dependent",
            "design": "the marker at position 2 is a deterministic function of the subject at position 1",
            "training": rows, "holdout": holdout,
            "annotation_policy": "gold spans are evaluation-only; induction consumes ids and tokens"}


def main() -> None:
    _write("alpha70_three_variable.json", three_variable())
    _write("alpha70_component_slots.json", component_slots())
    _write("alpha70_correlation.json", correlation())


if __name__ == "__main__":
    main()