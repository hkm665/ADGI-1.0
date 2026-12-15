"""Generate the alpha.73 novel-vocabulary corpus deterministically.

Training uses twenty subject words that appear often; holdout uses twenty different
subject words that never appear in training, each repeated several times so a
transductive assignment has evidence to work with. The frame and the marker rule are
identical to ``alpha72_gen_a.json`` so the only change is whether the subject word
was seen.

Run: python3 scripts/build_alpha73_novel_words.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

SEEN_SUBJECTS = ["nara", "beko", "dazi", "kero", "lome", "meko", "quill", "runi",
                 "sabu", "tavi", "zorp", "gesh", "hiba", "juno", "maku", "neso",
                 "obri", "pela", "puno", "vani"]
NOVEL_SUBJECTS = ["thale", "vurn", "kessa", "dorn", "plim", "yarrow", "ghent",
                  "osric", "belan", "cuvo", "draik", "fenna", "hollis", "irwin",
                  "jasp", "kelva", "lirra", "morn", "niven", "orla"]
OBJECTS = [f"o{i:02d}" for i in range(30)]
FRAME = ["ka", "S", "M", "JOIN", "zu", "O", "lo"]
MARKER = {0: "mi", 1: "mu"}
# Free variation: the marker follows the subject's class most of the time. Without it a
# single observation pins the class exactly and the evidence curve is a flat line.
NOISE_PERCENT = 10
CLASS = {s: i % 2 for i, s in enumerate(SEEN_SUBJECTS)}
CLASS.update({s: i % 2 for i, s in enumerate(NOVEL_SUBJECTS)})


def _marker(subject, index):
    base = MARKER[CLASS[subject]]
    if (index * 37 + 11) % 100 < NOISE_PERCENT:
        return MARKER[1 - CLASS[subject]]
    return base


def _row(subject, obj, rid, index=0):
    values = {"S": subject, "M": _marker(subject, index), "O": obj}
    tokens = [values.get(t, t) for t in FRAME]
    spans = [{"start": 0, "end": len(tokens)}]
    for i, token in enumerate(FRAME):
        if token in ("S", "M", "O"):
            spans.append({"start": i, "end": i + 1, "kind": "slot"})
    return {"id": rid, "tokens": tokens, "gold_spans": spans}


def main():
    train = []
    for si, subject in enumerate(SEEN_SUBJECTS):
        for oi, obj in enumerate(OBJECTS):
            if (si * 7 + oi * 3) % 11 == 0:
                continue
            train.append(_row(subject, obj, "", si * 31 + oi))
    for i, row in enumerate(train):
        row["id"] = f"tr-{i:04d}"

    holdout = []
    repeats = 10  # every novel word occurs this many times, so evidence is a knob
    for si, subject in enumerate(NOVEL_SUBJECTS):
        for k in range(repeats):
            obj = OBJECTS[(si * 3 + k * 7) % len(OBJECTS)]
            holdout.append(_row(subject, obj, "", si * 17 + k))
    for i, row in enumerate(holdout):
        row["id"] = f"ho-{i:04d}"

    payload = {
        "schema_version": 1,
        "provenance": ("alpha.73 novel-vocabulary corpus: identical frame and marker rule to "
                       "alpha72_gen_a, but every holdout subject word is absent from training"),
        "design": {"frame": "ka S M JOIN zu O lo", "classes": 2,
                   "seen_subjects": len(SEEN_SUBJECTS), "novel_subjects": len(NOVEL_SUBJECTS),
                   "objects": len(OBJECTS), "repeats_per_novel_word": repeats,
                   "marker_noise_percent": NOISE_PERCENT,
                   "note": ("the marker follows the subject's class with 10% free variation, so the "
                            "best achievable accuracy given a perfect class is 0.90, not 1.00")},
        "training": train,
        "holdout": holdout,
        "annotation_policy": "gold spans come from the generator, never from a model output",
    }
    path = OUT / "alpha73_novel_subjects.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(train)} train / {len(holdout)} holdout)")


if __name__ == "__main__":
    main()