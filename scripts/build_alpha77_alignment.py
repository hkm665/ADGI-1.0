"""Generate the two alpha.77 corpora: alignment earned from fillers, and alignment smeared away.

`alpha77_alignment_evidence.json`
    Two frames, eight tokens wide, different slot layouts. Fillers are role-specific: the
    subject slot only ever holds subject words, the object slot only objects, the marker
    slot only markers. Read a row against the wrong frame and role words land in slots that
    never hold them. That mismatch is evidence, and it survives replacing every frame
    literal -- which is exactly what the holdout does.

`alpha77_smeared_slots.json`
    Same frames, same literals, but every slot draws from one shared pool of words. Now a
    word is equally plausible in any slot, the margin collapses, and the only honest output
    is a refusal. This is the falsification probe: if the aligner still decides here, it is
    not reading evidence, it is guessing.

No accuracy is claimed on the smeared corpus. It has one job: to show that the aligner
falls silent when the evidence is removed.

Run: python3 scripts/build_alpha77_alignment.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

FRAMES = {
    "a1": ["ka", "S", "M", "JOIN", "zu", "O", "lo", "N"],     # slots 1,2,5,7
    "a2": ["po", "S", "M", "ne", "O", "ta", "N", "ko"],       # slots 1,2,4,6
}
NEW_LITERALS = ["ve", "gim", "zi", "pa", "do", "tri", "fi", "kep", "zo", "mul"]
# the smeared corpus uses frame literals taken from the filler pool, so no word marks a
# position as fixed
SMEARED_FRAMES = {
    "a1": ["p00", "S", "M", "p01", "p02", "O", "p03", "N"],
    "a2": ["p04", "S", "M", "p05", "O", "p06", "N", "p07"],
}
SMEARED_NEW_LITERALS = ["p08", "p09", "p10", "p11", "p12", "p13", "p14", "p15"]
SUBJECTS = ["nara", "beko", "dazi", "kero", "lome", "meko", "quill", "runi", "sabu", "tavi"]
OBJECTS = [f"o{i:02d}" for i in range(20)]
MARKER = {0: "mi", 1: "mu"}
OBJ_MARKER = {0: "na", 1: "nu"}
POOL = [f"p{i:02d}" for i in range(24)]
ROWS_PER_FRAME = 100
SMEARED_ROWS_PER_FRAME = 480


def _new_frames(frames, letters):
    letters = list(letters)
    return {frame + "x": [t if t in ("S", "M", "O", "N") else letters.pop(0) for t in template]
            for frame, template in frames.items()}


def _row(frames, frame, seed, smear, row_id):
    """One sentence. With smear, every slot is filled from the same pool."""
    if smear:
        values = {role: POOL[(seed * 4 + i) % len(POOL)]
                  for i, role in enumerate(("S", "M", "O", "N"))}
    else:
        values = {"S": SUBJECTS[seed % len(SUBJECTS)],
                  "M": MARKER[seed % 2],
                  "O": OBJECTS[seed % len(OBJECTS)],
                  "N": OBJ_MARKER[(seed // 2) % 2]}
    tokens = [values.get(t, t) for t in frames[frame]]
    spans = [{"start": 0, "end": len(tokens)}]
    spans += [{"start": i, "end": i + 1, "kind": "slot"}
              for i, token in enumerate(frames[frame]) if token in ("S", "M", "O", "N")]
    return {"id": row_id, "tokens": tokens, "gold_spans": spans, "meta": {"frame": frame}}


def _build(name, smear, note, rows=None):
    frames = SMEARED_FRAMES if smear else FRAMES
    new = _new_frames(frames, SMEARED_NEW_LITERALS if smear else NEW_LITERALS)
    rows = rows or ROWS_PER_FRAME
    training, holdout = [], []
    for frame in frames:
        for k in range(rows):
            training.append(_row(frames, frame, k, smear, f"{frame}-t{k:04d}"))
    for frame in new:
        for k in range(rows):
            holdout.append(_row(new, frame, k, smear, f"{frame}-h{k:04d}"))
    doc = {
        "schema_version": 1,
        "name": name,
        "design": {"frames": {**frames, **new},
                   "fillers_are_role_specific": not smear,
                   "note": note},
        "training": training,
        "holdout_new_literals": holdout,
        "holdout": holdout,
    }
    (OUT / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    return {"corpus": name, "training": len(training), "holdout": len(holdout)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = [
        _build("alpha77_alignment_evidence", False,
               "role-specific fillers: misalignment is visible even with new frame literals"),
        _build("alpha77_smeared_slots", True,
               "all slots share one pool: misalignment is invisible, so silence is required",
               rows=SMEARED_ROWS_PER_FRAME),
    ]
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()