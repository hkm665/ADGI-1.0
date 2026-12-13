"""Generate a corpus where the object class is decided by an interaction, not a level.

Design: two frames and two subject classes. An object word belongs to one of two
classes, and that class is decided by ``subject_class XOR frame``. The consequence is
deliberate:

* conditional on the subject class alone, every object splits 50/50 -> no classes;
* conditional on the frame alone, every object splits 50/50 -> no classes;
* conditional on the pair, every object sits in one cell -> clean classes.

That is the smallest setting in which a single-anchor class induction must fail and a
joint one can succeed, so the difference between them is a measurement rather than a
claim. The object class then decides a third marker, which is what the transfer is
scored against.

Run: python3 scripts/build_alpha74_joint_anchors.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

FRAMES = {
    "f1": ["ka", "S", "M", "JOIN", "zu", "O", "lo", "N"],
    "f2": ["po", "S", "M", "ne", "O", "ta", "N"],
}
SEEN_SUBJECTS = ["nara", "beko", "dazi", "kero", "lome", "meko", "quill", "runi",
                 "sabu", "tavi"]
NOVEL_SUBJECTS = ["zorp", "gesh", "hiba", "juno", "maku", "neso", "obri", "pela",
                  "puno", "vani"]
SEEN_OBJECTS = [f"o{i:02d}" for i in range(20)]
NOVEL_OBJECTS = [f"q{i:02d}" for i in range(20)]
CLASS = {s: i % 2 for i, s in enumerate(SEEN_SUBJECTS + NOVEL_SUBJECTS)}
MARKER = {0: "mi", 1: "mu"}
OBJECT_CLASS = {"na": 0, "nu": 1}          # marker that realises each object class
OBJ_MARKER = {0: "na", 1: "nu"}
NOISE_PERCENT = 8


# A word's class is intrinsic. The class decides which cells the word can appear in, so
# the cell selects the vocabulary rather than the other way round. Class 0 lives on the
# main diagonal of (frame, subject class), class 1 on the anti-diagonal: neither the
# frame nor the subject class projects them apart, only the pair does.
CELLS_OF = {0: {(0, 0), (1, 1)}, 1: {(0, 1), (1, 0)}}


def _object_class(obj_index: int) -> int:
    return 0 if obj_index < 10 else 1


def _allowed_objects(objects, frame_index, class_of_subject):
    cell = (frame_index, class_of_subject)
    return [o for i, o in enumerate(objects) if cell in CELLS_OF[_object_class(i)]]


def _deviate(seed: int) -> bool:
    return (seed * 41 + 7) % 100 < NOISE_PERCENT


def _row(frame_key, frame_index, subject, obj, seed):
    cls = CLASS[subject]
    index = SEEN_OBJECTS.index(obj) if obj in SEEN_OBJECTS else NOVEL_OBJECTS.index(obj)
    obj_class = _object_class(index)
    values = {"S": subject, "M": MARKER[cls], "O": obj, "N": OBJ_MARKER[obj_class]}
    if _deviate(seed):
        values["N"] = OBJ_MARKER[1 - obj_class]
    tokens = [values.get(t, t) for t in FRAMES[frame_key]]
    spans = [{"start": 0, "end": len(tokens)}]
    for i, token in enumerate(FRAMES[frame_key]):
        if token in ("S", "M", "O", "N"):
            spans.append({"start": i, "end": i + 1, "kind": "slot"})
    return {"id": "", "tokens": tokens, "gold_spans": spans,
            "meta": {"frame": frame_key, "object_class": obj_class}}


def main():
    train = []
    for fi, frame_key in enumerate(("f1", "f2")):
        for si, subject in enumerate(SEEN_SUBJECTS):
            for oi, obj in enumerate(_allowed_objects(SEEN_OBJECTS, fi, CLASS[subject])):
                train.append(_row(frame_key, fi, subject, obj, si * 29 + oi * 7 + fi))
    for i, row in enumerate(train):
        row["id"] = f"tr-{i:04d}"

    holdout = []
    repeats = 10  # two frames x five subjects means each novel object occurs ten times
    for fi, frame_key in enumerate(("f1", "f2")):
        for si, subject in enumerate(NOVEL_SUBJECTS[:5]):
            for oi, obj in enumerate(_allowed_objects(NOVEL_OBJECTS, fi, CLASS[subject])):
                holdout.append(_row(frame_key, fi, subject, obj, si * 31 + oi * 11 + fi))
    for i, row in enumerate(holdout):
        row["id"] = f"ho-{i:04d}"

    payload = {
        "schema_version": 1,
        "provenance": ("alpha.74 joint-anchor corpus: object class = subject_class XOR frame, so "
                       "either anchor alone is uninformative and only the pair separates"),
        "design": {
            "frames": {k: " ".join(v) for k, v in FRAMES.items()},
            "subject_classes": 2, "object_classes": 2,
            "rule": ("object class is intrinsic: class 0 may appear only in cells "
                     "{(f1,c0),(f2,c1)}, class 1 only in {(f1,c1),(f2,c0)}"),
            "marker_noise_percent": NOISE_PERCENT,
            "seen_objects": len(SEEN_OBJECTS), "novel_objects": len(NOVEL_OBJECTS),
            "repeats_per_novel_object": repeats,
            "note": "the third marker N realises the object class, so it is the transfer target",
        },
        "training": train,
        "holdout": holdout,
        "annotation_policy": "gold spans and the object class come from the generator",
    }
    path = OUT / "alpha74_joint_anchors.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(train)} train / {len(holdout)} holdout)")


if __name__ == "__main__":
    main()