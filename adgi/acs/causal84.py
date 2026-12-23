"""Causal discrimination: when several structures explain the data equally well, which experiment
would tell them apart, and is that experiment worth its cost?

The unit of work is no longer "find a structure". It is a loop:

    notice ambiguity -> enumerate the rivals -> choose a discriminating intervention ->
    predict what each rival would do -> run it -> eliminate -> keep the trace

Everything here is *simulated intervention*: the executor is part of the scenario, and a scenario can
be told to silently fail to apply the treatment, because a system that assumes every requested
intervention actually happened is not doing causal inference, it is doing bookkeeping.
"""
from __future__ import annotations

import dataclasses
import itertools
import random

VARIABLES = ("x1", "x2", "z")
GRID = tuple(itertools.product((0, 1), (0, 1), (0, 1)))     # (x1, x2, z)


def _f_xor(x1, x2, z):
    return x1 ^ x2


def _f_or(x1, x2, z):
    return x1 | x2


def _f_and(x1, x2, z):
    return x1 & x2


def _f_x1(x1, x2, z):
    return x1


def _f_x2(x1, x2, z):
    return x2


def _f_z(x1, x2, z):
    return z


HYPOTHESES = {
    "xor(x1,x2)": _f_xor,
    "or(x1,x2)": _f_or,
    "and(x1,x2)": _f_and,
    "x1": _f_x1,
    "x2": _f_x2,
    "z": _f_z,
}


@dataclasses.dataclass(frozen=True)
class Row:
    x1: int
    x2: int
    y: int
    z: int


@dataclasses.dataclass(frozen=True)
class Scenario:
    name: str
    truth: str
    support: tuple                 # observational support over (x1, x2)
    noise: float
    exec_fail: float               # probability the treatment is silently not applied
    costs: dict                    # variable -> cost per intervention
    budget: int
    interventable: tuple
    z_mode: str = "random"         # random | effect_of_y
    frozen: tuple = ()             # variables that never vary, even under intervention
    question: str = ""


SCENARIOS = {
    "equivalence": Scenario("equivalence", "xor(x1,x2)",
                            ((0, 0), (0, 1), (1, 0)), 0.02, 0.0,
                            {"x1": 1, "x2": 1, "z": 1}, 4, ("x1", "x2"),
                            question="xor and or agree on every observable cell; only a missing "
                                     "corner separates them"),
    "decoy": Scenario("decoy", "xor(x1,x2)",
                      ((0, 0), (0, 1), (1, 0), (1, 1)), 0.25, 0.0,
                      {"x1": 1, "x2": 1, "z": 3}, 6, ("x1", "x2", "z"),
                      z_mode="effect_of_y",
                      question="z is an effect of y and is cheaper than the truth under noise; "
                               "only do(z) refutes it, at triple cost"),
    "execution_failure": Scenario("execution_failure", "xor(x1,x2)",
                                  ((0, 0), (0, 1), (1, 0)), 0.02, 0.50,
                                  {"x1": 1, "x2": 1, "z": 1}, 8, ("x1", "x2"),
                                  question="xor and or are observationally tied, and a third of the "
                                           "interventions are silently not applied"),
    "unidentifiable": Scenario("unidentifiable", "xor(x1,x2)",
                               ((0, 0), (0, 1)), 0.0, 0.0,
                               {"x1": 1, "x2": 1, "z": 1}, 4, ("x2",), frozen=("x1",),
                               question="only x2 can be manipulated and x1 never varies; xor and x2 "
                                        "are identical on every reachable cell"),
}


def observe(scenario: Scenario, seed: int, n: int = 240) -> list[Row]:
    rng = random.Random(1100 + seed + len(scenario.name))
    truth_fn = HYPOTHESES[scenario.truth]
    rows = []
    for _ in range(n):
        x1, x2 = rng.choice(scenario.support)
        if "x1" in scenario.frozen:
            x1 = 0
        y = truth_fn(x1, x2, 0)
        if rng.random() < scenario.noise:
            y = 1 - y
        z = (y if rng.random() < 0.90 else 1 - y) if scenario.z_mode == "effect_of_y" \
            else rng.randint(0, 1)
        rows.append(Row(x1, x2, y, z))
    return rows


def intervene(scenario: Scenario, variable: str, value: int, seed: int, n: int = 120) -> dict:
    """Run do(variable = value). The treatment may silently fail, and that is reported honestly."""
    rng = random.Random(2200 + seed + 37 * len(scenario.name) + 11 * VARIABLES.index(variable)
                       + 7 * value)
    applied = rng.random() >= scenario.exec_fail
    truth_fn = HYPOTHESES[scenario.truth]
    others = [v for v in ("x1", "x2") if v != variable]
    rows = []
    for _ in range(n):
        assignment = {v: 0 if v in scenario.frozen else rng.randint(0, 1) for v in VARIABLES}
        if applied:
            assignment[variable] = value
        y = truth_fn(assignment["x1"], assignment["x2"], assignment["z"])
        if rng.random() < scenario.noise:
            y = 1 - y
        rows.append(Row(assignment["x1"], assignment["x2"], y, assignment["z"]))
    return {"rows": rows, "applied": applied, "variable": variable, "value": value,
            "cost": scenario.costs[variable]}


def accuracy(hypothesis: str, rows) -> float:
    fn = HYPOTHESES[hypothesis]
    return sum(1 for r in rows if fn(r.x1, r.x2, r.z) == r.y) / len(rows)


def consistency_tolerance(rows) -> float:
    import math
    n = len(rows)
    return max(0.04, 2.0 * math.sqrt(0.25 / max(n, 2)))


def survivors(rows, candidates=None) -> list[str]:
    """Keep every hypothesis the data cannot exclude: elimination, not ranking."""
    candidates = list(candidates or HYPOTHESES)
    scored = {h: accuracy(h, rows) for h in HYPOTHESES}
    best = max(scored.values())
    tolerance = consistency_tolerance(rows)
    return sorted(h for h in candidates if scored[h] >= best - tolerance)
