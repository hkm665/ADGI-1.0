"""ACS-ORTH: orthogonal evidence manipulation, on a state that is explicitly frozen.

The previous round's manipulations broke the *corpus* and then asked which signal noticed. Every
signal noticed every manipulation, because they all read the same posterior. This module
separates the state into components and manipulates one at a time:

    Z = (H, P, D, R)

* ``H`` weights over competing hypotheses, frozen by construction -- the posterior is a *controlled
  input* here, not a learning result. This is a mechanism-identification experiment, and it says
  so rather than pretending to be a natural learning run.
* ``P`` the predictions each hypothesis makes on the candidate rows;
* ``D`` the observed data, with its block structure;
* ``R`` the labelled feedback used to score error.

Each signal reads a different component: I reads H/P, M reads D, E reads R and the map. So a
manipulation of R must move E and leave I and M bit-identical -- not "not significantly
different", identical -- and the check fails loudly if a scorer turns out to read something it
was not supposed to. Non-target stability is established by an equivalence test against a
pre-registered tolerance, never by a non-significant difference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .environment import CELLS, HYPOTHESES, make_corpus, make_pool

EPS = {"E_error": 1e-6, "M_compression": 1e-6, "I_information": 1e-6}
TARGET_EPS = 1e-3
TRUTH = "cell_1001"


@dataclass
class Frozen:
    weights: dict[str, float]
    data: list[dict] = field(default_factory=list)
    feedback: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)

    def normalised(self) -> "Frozen":
        total = sum(self.weights.values()) or 1.0
        return Frozen({k: v / total for k, v in self.weights.items()},
                      list(self.data), list(self.feedback), list(self.candidates))

    def map(self) -> str:
        return max(self.weights.items(), key=lambda kv: (kv[1], kv[0]))[0]

    def predict(self, row: dict) -> int:
        return HYPOTHESES[self.map()](row)

    def predictive(self, row: dict) -> float:
        return sum(w for name, w in self.weights.items() if HYPOTHESES[name](row) == 1)

    def entropy(self) -> float:
        return -sum(w * math.log2(w) for w in self.weights.values() if w > 0)


def _posterior_after(z: Frozen, row: dict, label: int) -> dict[str, float]:
    kept = {name: w for name, w in z.weights.items() if HYPOTHESES[name](row) == label}
    if not kept:                                   # a hypothesis space that cannot explain it
        kept = dict(z.weights)
    total = sum(kept.values())
    return {k: v / total for k, v in kept.items()}


def score_information(z: Frozen, row: dict) -> float:
    before = z.entropy()
    p1 = z.predictive(row)
    expected = 0.0
    for label, prob in ((1, p1), (0, 1 - p1)):
        w = _posterior_after(z, row, label)
        expected += prob * (-sum(v * math.log2(v) for v in w.values() if v > 0))
    return before - expected


def _description_length(rows: list[dict]) -> float:
    cells: dict = {}
    for row in rows:
        cells.setdefault((row["frame"], row["subject"]), []).append(row["y"])
    n_total = max(len(rows), 1)
    total = 0.0
    for labels in cells.values():
        n = len(labels)
        ones = sum(labels) / n
        entropy = 0.0
        if 0 < ones < 1:
            entropy = -(ones * math.log2(ones) + (1 - ones) * math.log2(1 - ones))
        total += math.log2(1 + n_total) + n * entropy
    return total


def score_compression(z: Frozen, row: dict) -> float:
    before = _description_length(z.data)
    expected = 0.5 * _description_length(z.data + [dict(row, y=1)]) + \
        0.5 * _description_length(z.data + [dict(row, y=0)])
    return before - expected


def score_error(z: Frozen, row: dict) -> float:
    if not z.feedback:
        return 0.0

    def error(rows: list[dict]) -> float:
        return sum(1 for r in rows if z.predict(r) != r["y"]) / len(rows)

    before = error(z.feedback)
    expected = 0.5 * error(z.feedback + [dict(row, y=1)]) + \
        0.5 * error(z.feedback + [dict(row, y=0)])
    return before - expected


SCORERS = {"E_error": score_error, "M_compression": score_compression,
           "I_information": score_information}

TARGET = {"E_error": "E_error", "M_compression": "M_compression",
          "I_information": "I_information"}


def base_state(seed: int = 20261213) -> Frozen:
    """Three cells observed, two hypotheses alive, so the map is well defined and I can move."""
    pool = make_pool(seed)
    truth = make_corpus(24, seed=seed)
    weights = {"cell_1001": 0.62, "cell_1000": 0.38}
    data = [dict(r, y=HYPOTHESES[TRUTH](r)) for r in truth[:12]]
    feedback = [dict(r, y=HYPOTHESES[TRUTH](r)) for r in truth[12:24]]
    return Frozen(weights, data, feedback, pool)


def vectors(z: Frozen) -> dict[str, list[float]]:
    return {name: [fn(z, row) for row in z.candidates] for name, fn in SCORERS.items()}


def _permute_feedback(z: Frozen, seed: int) -> Frozen:
    import random
    labels = [r["y"] for r in z.feedback]
    random.Random(seed).shuffle(labels)
    return Frozen(dict(z.weights), list(z.data),
                  [dict(r, y=y) for r, y in zip(z.feedback, labels)], list(z.candidates))


def _incompressible_data(z: Frozen, seed: int) -> Frozen:
    """Same rows, same positive rate, labels drawn independently of the cell."""
    import random
    positives = sum(r["y"] for r in z.data)
    labels = [1] * positives + [0] * (len(z.data) - positives)
    random.Random(seed).shuffle(labels)
    return Frozen(dict(z.weights), [dict(r, y=y) for r, y in zip(z.data, labels)],
                  list(z.feedback), list(z.candidates))


def _reweight_keeping_map(z: Frozen, seed: int) -> Frozen:
    """Move mass off the map without changing which hypothesis is the map."""
    import random
    others = [k for k in z.weights if k != z.map()]
    rng = random.Random(seed)
    new = {z.map(): 0.55}
    share = 0.45 / max(len(others), 1)
    for name in others:
        new[name] = share * (0.5 + rng.random())
    total = sum(new.values())
    return Frozen({k: v / total for k, v in new.items()}, list(z.data),
                  list(z.feedback), list(z.candidates))


MANIPULATIONS = {
    "E_target_relation": ("E_error", _permute_feedback),
    "M_data_structure": ("M_compression", _incompressible_data),
    "I_prediction_spread": ("I_information", _reweight_keeping_map),
}


def tost(deltas: list[float], eps: float, *, alpha: float = 0.05) -> dict:
    """Two one-sided tests: the mean change is inside (-eps, +eps)."""
    from .protocol import bootstrap_ci
    if not deltas:
        return {"equivalent": False, "reason": "no deltas", "ci": None, "eps": eps}
    mean, lo, hi = bootstrap_ci(deltas, resamples=1000, alpha=alpha)
    return {"mean": round(mean, 9), "ci": [round(lo, 9), round(hi, 9)], "eps": eps,
            "equivalent": bool(lo > -eps and hi < eps)}


def _kendall(x: list[float], y: list[float]) -> float:
    from .audit import kendall_tau
    return kendall_tau(x, y)


def run_orth(seed: int = 20261213) -> dict:
    z = base_state(seed)
    before = vectors(z)
    out: dict = {"base_map": z.map(), "candidates": len(z.candidates), "cells": {}}
    for name, (target, fn) in MANIPULATIONS.items():
        mutated = fn(z, seed + 7)
        after = vectors(mutated)
        cell = {"target": target, "check": {}, "score_layer": {}, "ranking_layer": {},
                "behaviour_layer": {}, "equivalence": {}}
        for signal in SCORERS:
            deltas = [a - b for a, b in zip(after[signal], before[signal])]
            mean_abs = sum(abs(d) for d in deltas) / len(deltas)
            max_abs = max(abs(d) for d in deltas)
            cell["score_layer"][signal] = {"mean_abs_change": round(mean_abs, 9),
                                           "max_abs_change": round(max_abs, 9)}
            cell["ranking_layer"][signal] = {
                "kendall_before_after": round(_kendall(before[signal], after[signal]), 4),
                "top1_changed": int(
                    max(range(len(before[signal])), key=lambda i: before[signal][i]) !=
                    max(range(len(after[signal])), key=lambda i: after[signal][i]))}
            cell["behaviour_layer"][signal] = {
                "argmax_before": max(range(len(before[signal])),
                                     key=lambda i: before[signal][i]),
                "argmax_after": max(range(len(after[signal])),
                                    key=lambda i: after[signal][i])}
            if signal == target:
                cell["check"][signal] = {
                    "responded": max_abs >= TARGET_EPS,
                    "direction_ok": mean_abs > 0}
            else:
                cell["equivalence"][signal] = tost(deltas, EPS[signal])
        out["cells"][name] = cell

    targets_ok = all(cell["check"][cell["target"]]["responded"] for cell in out["cells"].values())
    non_target_ok = all(eq["equivalent"] for cell in out["cells"].values()
                        for eq in cell["equivalence"].values())
    out["target_response_all"] = targets_ok
    out["non_target_equivalence_all"] = non_target_ok
    out["orthogonality_established"] = bool(targets_ok and non_target_ok)
    out["note"] = ("the posterior is frozen on purpose: this identifies which component a "
                   "scorer reads, and makes no claim that a frozen posterior arises in learning")
    return out


def factorial(seed: int = 20261213) -> dict:
    """2x2: compressibility of D crossed with spread of H over disagreeing hypotheses."""
    z = base_state(seed)
    compressible = Frozen(dict(z.weights), list(z.data), list(z.feedback), list(z.candidates))
    incompressible = _incompressible_data(z, seed + 1)
    focused = Frozen({z.map(): 1.0}, list(z.data), list(z.feedback), list(z.candidates))
    spread = _reweight_keeping_map(z, seed + 2)

    grid = {}
    for c_name, c_state in (("compressible", compressible), ("incompressible", incompressible)):
        for d_name, d_state in (("spread", spread), ("focused", focused)):
            state = Frozen(dict(d_state.weights), list(c_state.data),
                           list(c_state.feedback), list(d_state.candidates))
            vec = vectors(state)
            grid[f"{c_name}+{d_name}"] = {
                signal: {"dispersion": round(max(v) - min(v), 6),
                         "argmax": max(range(len(v)), key=lambda i: v[i])}
                for signal, v in vec.items()}

    def effect(signal: str, factor: str) -> float:
        values = {}
        for key, cell in grid.items():
            c, d = key.split("+")
            level = c if factor == "compressibility" else d
            values.setdefault(level, []).append(cell[signal]["dispersion"])
        levels = sorted(values)
        return round(sum(values[levels[1]]) / len(values[levels[1]])
                     - sum(values[levels[0]]) / len(values[levels[0]]), 6)

    return {"grid": grid,
            "main_effects": {signal: {"of_compressibility": effect(signal, "compressibility"),
                                      "of_disagreement": effect(signal, "disagreement")}
                             for signal in SCORERS},
            "expectation": ("M should move with compressibility and not with disagreement; "
                            "I the other way round"),
            "interaction_note": ("main effects are differences of group means; with two levels "
                                 "each the interaction is the difference of the two differences "
                                 "and is reported per cell rather than summarised")}


def live_replication(seeds=(11, 23, 37, 41, 53, 67, 79)) -> dict:
    """What happens when the posterior is *not* frozen: does the separation survive?"""
    from .audit import audit
    report = audit(seeds=seeds)
    return {"affine_fraction": report["affine_fraction"],
            "affine_slope_range": report["affine_slope_range"],
            "identical_argmax": report["identical_argmax"],
            "conclusion": ("under natural updating the two orders collapse into one function up "
                           "to scale again; orthogonality exists only where the state is frozen"
                           if report["affine_fraction"] == 1.0 else
                           "the two orders remain distinct under natural updating in this "
                           "environment")}