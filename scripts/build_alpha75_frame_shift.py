"""Generate the alpha.75 corpus: the same construction, restated in a vocabulary nobody saw.

Training keeps alpha.74's two frames. The holdout has two halves: objects never seen in a
frame that *was* seen, and objects never seen in a frame that was *never* seen -- same
slot layout as ``f1``, every literal replaced.

That split is the whole point. It separates "the class transfers to a new word" from "the
class transfers to a new construction". alpha.74 answered the first. This corpus asks the
second, and it can only be answered by holding the shape fixed while changing the words.

Run: python3 scripts/build_alpha75_frame_shift.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery" / "alpha75_frame_shift.json"

FRAMES = {
    # training
    "f1": ["ka", "S", "M", "JOIN", "zu", "O", "lo", "N"],
    "f2": ["po", "S", "M", "ne", "O", "ta", "N"],
    # unseen frame: identical slot layout to f1 (1,2,5,7), zero shared literals
    "f3": ["ve", "S", "M", "gim", "zi", "O", "pa", "N"],
    # unseen shape: nine tokens, slots at 1,2,6,8 -- same construction, different skeleton
    "f4": ["do", "S", "M", "tril", "fi", "vo", "O", "kep", "N"],
}
LAYOUT_EQUIVALENT = {"f1": "f1", "f2": "f2", "f3": "f1", "f4": "f1"}   # f3 stands where f1 stands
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
    index = objects.index(obj)
    obj_class = _object_class(index)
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
    return 0 if LAYOUT_EQUIVALENT[frame] == "f1" else 1


def main():
    training, seen, unseen_frame, unseen_shape = [], [], [], []
    seed = 0
    for frame in ("f1", "f2"):
        for subject in SUBJECTS:
            pool = _allowed(OBJECTS, _frame_index(frame), CLASS[subject])
            for obj in pool:
                seed += 1
                training.append(_row(frame, subject, obj, seed,
                                     f"{frame}-t{seed:04d}", OBJECTS))
    for frame in ("f1", "f2"):
        for subject in NOVEL_SUBJECTS:
            pool = _allowed(NOVEL_OBJECTS, _frame_index(frame), CLASS[subject])
            for obj in pool:
                seed += 1
                seen.append(_row(frame, subject, obj, seed,
                                 f"{frame}-h{seed:04d}", NOVEL_OBJECTS))
    for subject in NOVEL_SUBJECTS:
        pool = _allowed(NOVEL_OBJECTS, _frame_index("f3"), CLASS[subject])
        for obj in pool:
            seed += 1
            unseen_frame.append(_row("f3", subject, obj, seed,
                                     f"f3-h{seed:04d}", NOVEL_OBJECTS))

    for subject in NOVEL_SUBJECTS:
        pool = _allowed(NOVEL_OBJECTS, _frame_index("f4"), CLASS[subject])
        for obj in pool:
            seed += 1
            unseen_shape.append(_row("f4", subject, obj, seed,
                                     f"f4-h{seed:04d}", NOVEL_OBJECTS))

    doc = {
        "schema_version": 1,
        "name": "alpha75_frame_shift",
        "design": {
            "frames": FRAMES,
            "layout_equivalent": LAYOUT_EQUIVALENT,
            "marker_realises_object_class": OBJ_MARKER,
            "subject_marker": MARKER,
            "marker_noise_percent": NOISE_PERCENT,
            "selection_restriction": {str(k): sorted(v) for k, v in CELLS_OF.items()},
            "note": ("f3 has f1's slot layout and none of its literals. Training never "
                     "mentions f3. The two holdout halves differ only in whether the frame "
                     "vocabulary is new, not in the class structure."),
        },
        "training": training,
        "holdout_seen_frame": seen,
        "holdout_unseen_frame": unseen_frame,
        "holdout_unseen_shape": unseen_shape,
        "holdout": seen + unseen_frame + unseen_shape,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"wrote": str(OUT.relative_to(ROOT)), "training": len(training),
                      "holdout_seen_frame": len(seen),
                      "holdout_unseen_frame": len(unseen_frame),
                      "holdout_unseen_shape": len(unseen_shape)}, indent=1))


if __name__ == "__main__":
    main()