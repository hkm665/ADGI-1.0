"""Generate the alpha.72 cross-generator corpora deterministically.

The four generators share one abstract structure -- a frame with a subject, an
agreement marker determined by the subject's class, and an object -- and differ
in exactly one surface factor each, so the transfer drop can be attributed.

  gen_a            frame KA _ _ JOIN ZU _ LO          (the alpha.71 corpus)
  gen_b1_reordered same lexicon, frame order reversed
  gen_b2_disjoint  different lexicon, different order, marker before subject
  gen_b3_newcontent same frame and order as A, content words never seen in A

Run: python3 scripts/build_alpha72_cross_generator.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

SUBJECTS = ["nara", "beko", "dazi", "kero", "lome", "meko", "quill", "runi",
            "sabu", "tavi", "zorp", "gesh", "hiba", "juno", "maku", "neso",
            "obri", "pela", "puno", "vani"]
OBJECTS = [f"o{i:02d}" for i in range(30)]
NEW_SUBJECTS = ["thale", "vurn", "kessa", "dorn", "plim", "yarrow", "ghent",
                "osric", "belan", "cuvo", "draik", "fenna", "hollis", "irwin",
                "jasp", "kelva", "lirra", "morn", "niven", "orla"]
NEW_OBJECTS = [f"q{i:02d}" for i in range(30)]

CLASS = {s: i % 2 for i, s in enumerate(SUBJECTS)}
CLASS.update({s: i % 2 for i, s in enumerate(NEW_SUBJECTS)})
MARKER = {0: "mi", 1: "mu"}

def _rows(subjects, objects, frame):
    """frame: list of tokens where 'S','M','O' are placeholders."""
    rows = []
    for si, s in enumerate(subjects):
        for oi, o in enumerate(objects):
            if (si * 7 + oi * 3) % 11 == 0:
                continue  # deterministic thinning so the sets are not rectangular
            values = {"S": s, "M": MARKER[CLASS[s]], "O": o}
            tokens = [values.get(t, t) for t in frame]
            spans = [{"start": 0, "end": len(tokens)}]
            for i, token in enumerate(frame):
                if token in ("S", "M", "O"):
                    spans.append({"start": i, "end": i + 1, "kind": "slot"})
            rows.append({"id": "", "tokens": tokens, "gold_spans": spans})
    return rows


def _split(rows, holdout_every=19):
    train, holdout = [], []
    for i, r in enumerate(rows):
        (holdout if i % holdout_every == 0 else train).append(r)
    for i, r in enumerate(train):
        r["id"] = f"tr-{i:04d}"
    for i, r in enumerate(holdout):
        r["id"] = f"ho-{i:04d}"
    return train, holdout


def _write(name, train, holdout, provenance):
    payload = {
        "schema_version": 1,
        "provenance": provenance,
        "design": {"marker_rule": "marker is decided by the subject's agreement class",
                   "classes": 2, "subjects": len(SUBJECTS), "objects": len(OBJECTS)},
        "training": train,
        "holdout": holdout,
        "annotation_policy": "gold spans come from the generator, never from a model output",
    }
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(train)} train / {len(holdout)} holdout)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    frame_a = ["ka", "S", "M", "JOIN", "zu", "O", "lo"]
    tr, ho = _split(_rows(SUBJECTS, OBJECTS, frame_a))
    _write("alpha72_gen_a.json", tr, ho, "alpha.72 gen A: baseline frame, marker after subject")

    frame_b1 = ["lo", "S", "M", "zu", "JOIN", "O", "ka"]
    tr, ho = _split(_rows(SUBJECTS, OBJECTS, frame_b1))
    _write("alpha72_gen_b1_reordered.json", tr, ho,
           "alpha.72 gen B1: identical lexicon to A, frame order reversed")

    frame_b2 = ["plash", "S", "M", "trell", "O", "vosh"]
    tr, ho = _split(_rows(NEW_SUBJECTS, NEW_OBJECTS, frame_b2))
    _write("alpha72_gen_b2_disjoint.json", tr, ho,
           "alpha.72 gen B2: disjoint lexicon, different order, marker after subject")

    tr, ho = _split(_rows(NEW_SUBJECTS, NEW_OBJECTS, frame_a))
    _write("alpha72_gen_b3_newcontent.json", tr, ho,
           "alpha.72 gen B3: same frame and order as A, content words unseen in A")


if __name__ == "__main__":
    main()