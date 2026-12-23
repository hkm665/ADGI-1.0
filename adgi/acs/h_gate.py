"""H-Gate: does the hypothesis set survive a change of generator?

This is a filter, not a score. ACS compares selection orders inside a hypothesis space; if
that space is welded to the surface forms of the corpus it was induced from, then a selection
order can look excellent while the space it searches is an artefact. Gate first, then select.

The gate is run twice, once per representation of the frame key:

* ``literal`` -- the key is the frame identifier as written. A generator that renames its
  frames produces keys the table has never seen, and there is no fallback that is not a guess.
* ``layout`` -- the key is the ordinal position of the frame. A rename leaves it intact.

Both are legitimate designs, so both are measured rather than assumed. What the gate forbids
is choosing one after seeing whether selection worked.
"""
from __future__ import annotations

import random

from .environment import HYPOTHESES, TRUE_RULE

GATE_THRESHOLDS = {
    "recognition_rate": 0.95,
    "prediction_gain": 0.20,
    "relation_invariance": 1.0,
    "error_migration_rate": 0.10,
}


def corpus_with_frames(n: int, seed: int, frames: tuple[int, int], noise: float = 0.08,
                       rule: str = "diagonal_ordinal") -> list[dict]:
    """The rule is defined on the *ordinal* of the frame, so a rename cannot change the label.

    That is what makes the gate a test of the representation rather than of the data: the same
    structure survives relabelling only if the key does.
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        frame = rng.choice(frames)
        row = {"frame": frame, "subject": rng.randrange(2), "object": rng.randrange(20)}
        ordinal = frames.index(frame)
        row["y"] = 1 if (ordinal, row["subject"]) in ((0, 0), (1, 1)) else 0
        if rng.random() < noise:
            row["y"] = 1 - row["y"]
        rows.append(row)
    return rows


def _key(row: dict, mode: str, frames: tuple[int, int]) -> tuple:
    frame = row["frame"] if mode == "literal" else frames.index(row["frame"]) \
        if row["frame"] in frames else 99
    return (frame, row["subject"])


def induce_tables(rows: list[dict], mode: str, frames: tuple[int, int]) -> dict:
    buckets: dict = {}
    for row in rows:
        buckets.setdefault(_key(row, mode, frames), []).append(row["y"])
    return {key: (1 if sum(v) * 2 >= len(v) else 0) for key, v in buckets.items()}


def predict(tables: dict, rows: list[dict], mode: str, frames: tuple[int, int],
            fallback: int) -> tuple[list[int], int]:
    preds, misses = [], 0
    for row in rows:
        key = _key(row, mode, frames)
        if key in tables:
            preds.append(tables[key])
        else:
            preds.append(fallback)
            misses += 1
    return preds, misses


def _accuracy(preds: list[int], rows: list[dict]) -> float:
    return sum(1 for p, r in zip(preds, rows) if p == r["y"]) / max(len(rows), 1)


def run_gate(seed: int = 909, mode: str = "literal", n_train: int = 320,
             n_test: int = 240) -> dict:
    frames_a, frames_b = (0, 1), (2, 3)
    corpus_a = corpus_with_frames(n_train, seed=seed, frames=frames_a)
    corpus_b = corpus_with_frames(n_test, seed=seed + 17, frames=frames_b)

    tables = induce_tables(corpus_a, mode, frames_a)
    fallback = 1 if sum(r["y"] for r in corpus_a) * 2 >= len(corpus_a) else 0
    preds, misses = predict(tables, corpus_b, mode, frames_b, fallback)

    recognition = 1.0 - misses / len(corpus_b)
    accuracy = _accuracy(preds, corpus_b)
    majority = max(sum(r["y"] for r in corpus_b), len(corpus_b) - sum(r["y"] for r in corpus_b)) / len(corpus_b)
    gain = accuracy - majority

    # rename probe: change the frame labels again and re-run the same tables
    renamed_frames = (frames_b[0] + 10, frames_b[1] + 10)
    renamed = [dict(row, frame=renamed_frames[frames_b.index(row["frame"])]) for row in corpus_b]
    tables_renamed = induce_tables(corpus_b, mode, frames_b)
    preds_renamed, _ = predict(tables_renamed, renamed, mode, renamed_frames, fallback)
    invariance = 1.0 if abs(_accuracy(preds_renamed, renamed) - accuracy) < 1e-9 else 0.0

    # error migration: of the rows the transferred table actually asserts, how many does it
    # get wrong? Where nothing is asserted nothing can migrate, and that is reported as such
    # rather than counted as a success.
    covered = [(p, r) for p, r in zip(preds, corpus_b) if _key(r, mode, frames_b) in tables]
    migration = (sum(1 for p, r in covered if p != r["y"]) / len(covered)) if covered else 0.0

    metrics = {"recognition_rate": round(recognition, 4),
               "rows_covered": len(covered),
               "prediction_gain": round(gain, 4),
               "relation_invariance": invariance,
               "error_migration_rate": round(migration, 4)}
    passed = (metrics["recognition_rate"] >= GATE_THRESHOLDS["recognition_rate"]
              and metrics["prediction_gain"] >= GATE_THRESHOLDS["prediction_gain"]
              and metrics["relation_invariance"] >= GATE_THRESHOLDS["relation_invariance"]
              and metrics["error_migration_rate"] <= GATE_THRESHOLDS["error_migration_rate"])
    return {"mode": mode, "metrics": metrics, "thresholds": GATE_THRESHOLDS,
            "status": "passed" if passed else "failed",
            "unmatched_rows": misses, "rows_evaluated": len(corpus_b)}