"""Generate the alpha.76 corpus: two frames of equal width and different layout.

Without this corpus the selection protocol of alpha.76 would only ever be tested on a
corpus where the width key happens to be right. Here width is deliberately too coarse --
both training frames are eight tokens wide -- so a key made of (width, slot count) merges
them and destroys the classes. The point is to see whether the protocol notices.

Run: python3 scripts/build_alpha76_layout_vs_width.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery" / "alpha76_layout_vs_width.json"

FRAMES = {
    "g1": ["ka", "S", "M", "JOIN", "zu", "O", "lo", "N"],      # slots 1,2,5,7 -- width 8
    "g2": ["po", "S", "M", "ne", "O", "ta", "N", "ko"],        # slots 1,2,4,6 -- width 8
    #
    "g3": ["ve", "S", "M", "gim", "zi", "O", "pa", "N"],       # g1's layout, new words
    "g4": ["do", "S", "M", "tri", "fi", "O", "kep", "ka"],     # g2's layout, new words
}
LAYOUT_EQUIVALENT = {"g1": "g1", "g2": "g2", "g3": "g1", "g4": "g2"}
SUBJECTS = ["nara", "beko", "dazi", "kero", "lome", "meko", "quill", "runi", "sabu", "tavi"]
NOVEL_SUBJECTS = ["zorp", "gesh", "hiba", "juno", "maku", "neso", "obri", "pela", "puno", "vani"]
OBJECTS = [f"o{i:02d}" for i in range(20)]
NOVEL_OBJECTS = [f"q{i:02d}" for i in range(20)]
CLASS = {s: i % 2 for i, s in enumerate(SUBJECTS + NOVEL_SUBJECTS)}
MARKER = {0: "mi", 1: "mu"}
OBJ_MARKER = {0: "na", 1: "nu"}
NOISE_PERCENT = 8
CELLS_OF = {0: {(0, 0), (1, 1)}, 1: {(0, 1), (1, 0)}}


def _object_class(index: int) -> int:
    return 0 if index < 10 else 1


def _allowed(objects, frame_index, subject_class):
    cell = (frame_index, subject_class)
    return [o for i, o in enumerate(objects) if cell in CELLS_OF[_object_class(i)]]


def _deviate(seed: int) -> bool:
    return (seed * 41 + 7) % 100 < NOISE_PERCENT


def _row(frame, subject, obj, seed, row_id, objects):
    cls = CLASS[subject]
    obj_class = _object_class(objects.index(obj))
    values = {"S": subject, "M": MARKER[cls], "O": obj, "N": OBJ_MARKER[obj_class]}
    if _deviate(seed):
        values["N"] = OBJ_MARKER[1 - obj_class]
    tokens = [values.get(t, t) for t in FRAMES[frame]]
    spans = [{"start": 0, "end": len(tokens)}]
    spans += [{"start": i, "end": i + 1, "kind": "slot"}
              for i, token in enumerate(FRAMES[frame]) if token in ("S", "M", "O", "N")]
    return {"id": row_id, "tokens": tokens, "gold_spans": spans,
            "meta": {"frame": frame, "object_class": obj_class}}


def _frame_index(frame):
    return 0 if LAYOUT_EQUIVALENT[frame] == "g1" else 1


def main():
    training, seen, novel_vocab, novel_vocab_b = [], [], [], []
    seed = 0
    for frame in ("g1", "g2"):
        for subject in SUBJECTS:
            for obj in _allowed(OBJECTS, _frame_index(frame), CLASS[subject]):
                seed += 1
                training.append(_row(frame, subject, obj, seed, f"{frame}-t{seed:04d}", OBJECTS))
    for frame in ("g1", "g2"):
        for subject in NOVEL_SUBJECTS:
            for obj in _allowed(NOVEL_OBJECTS, _frame_index(frame), CLASS[subject]):
                seed += 1
                seen.append(_row(frame, subject, obj, seed, f"{frame}-h{seed:04d}", NOVEL_OBJECTS))
    for frame in ("g3", "g4"):
        bucket = novel_vocab if frame == "g3" else novel_vocab_b
        for subject in NOVEL_SUBJECTS:
            for obj in _allowed(NOVEL_OBJECTS, _frame_index(frame), CLASS[subject]):
                seed += 1
                bucket.append(_row(frame, subject, obj, seed,
                                   f"{frame}-h{seed:04d}", NOVEL_OBJECTS))
    doc = {
        "schema_version": 1,
        "name": "alpha76_layout_vs_width",
        "design": {
            "frames": FRAMES,
            "layout_equivalent": LAYOUT_EQUIVALENT,
            "identical_width": True,
            "marker_realises_object_class": OBJ_MARKER,
            "marker_noise_percent": NOISE_PERCENT,
            "note": ("both training frames are eight tokens wide, so (width, slot count) is "
                     "the same for both. Only the slot positions separate them."),
        },
        "training": training,
        "holdout_seen_frame": seen,
        "holdout_new_vocabulary": novel_vocab,
        "holdout_new_vocabulary_other_layout": novel_vocab_b,
        "holdout": seen + novel_vocab + novel_vocab_b,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"wrote": str(OUT.relative_to(ROOT)), "training": len(training),
                      "holdout_seen_frame": len(seen),
                      "holdout_new_vocabulary": len(novel_vocab),
                      "holdout_new_vocabulary_other_layout": len(novel_vocab_b)}, indent=1))


if __name__ == "__main__":
    main()