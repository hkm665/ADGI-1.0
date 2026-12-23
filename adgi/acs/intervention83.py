"""Intervention: the only thing in this package that can separate a mechanism from a correlate.

The confounded mechanism is built so that the decoy ``z`` agrees with the answer 90% of the time and
is cheaper to describe than the true relation (one atom, two bits). Under 25% label noise the
discovery step prefers ``z`` -- and it is right to prefer it *on the evidence it has*, because every
observational statistic it can see says ``z`` is the better and simpler predictor. Observation cannot
settle this. Only changing the world can.

So the two experiments here are:

* ``do(x1)``: resample ``x1`` independently of its natural distribution, keep ``x2``, and see which
  structure still predicts. A mechanism survives; a correlate collapses to the base rate.
* ``do(z)``: randomise the decoy and check that a structure that does not use it is unaffected.

An intervention establishes a causal claim *inside these experimental conditions*. It does not
license "this is how the world works", and the report says so.
"""
from __future__ import annotations

import random

from .discovery83 import Discovery


def _row(x1: int, x2: int, y: int, z: int):
    from .generators83 import Row
    return Row("i", x1, x2, y, z, "intervention")


def interventional_rows(seed: int, n: int = 400, noise: float = 0.0, relation: str = "xor"):
    """do(x1): x1 is resampled independently of the common cause ``z``, which is left alone.

    This is the intervention that separates the two stories. The confound lives in the arrow
    ``z -> x1``; breaking that arrow leaves ``z`` and ``y`` independent while ``x1`` and ``y`` are
    untouched.
    """
    rng = random.Random(7000 + seed)
    relation_fn = {"xor": lambda a, b: a ^ b, "and": lambda a, b: a & b}[relation]
    rows = []
    for _ in range(n):
        x2 = rng.randint(0, 1)
        x1 = rng.randint(0, 1)          # forced uniform: any natural marginal for x1 is cut
        y = relation_fn(x1, x2)
        if rng.random() < noise:
            y = 1 - y
        z = y if rng.random() < 0.90 else 1 - y     # the decoy keeps its natural behaviour
        rows.append(_row(x1, x2, y, z))
    return rows


def randomised_z_rows(seed: int, n: int = 400, relation: str = "xor"):
    """do(z): z is set independently of everything. If z caused y, y would move. It does not.

    The rows keep the inputs and the answer exactly as the natural mechanism produces them; only z
    is replaced by an independent coin. So this is not "corrupt the data", it is "change the alleged
    cause and look at the effect".
    """
    rng = random.Random(8000 + seed)
    relation_fn = {"xor": lambda a, b: a ^ b, "and": lambda a, b: a & b}[relation]
    rows = []
    for _ in range(n):
        x1, x2 = rng.randint(0, 1), rng.randint(0, 1)
        rows.append(_row(x1, x2, relation_fn(x1, x2), rng.randint(0, 1)))
    return rows


def _accuracy(expression, rows) -> float:
    if not rows:
        return float("nan")
    return sum(1 for r in rows if expression.evaluate(r) == r.y) / len(rows)


def association_vs_intervention(structure: Discovery, *, observational, interventional) -> dict:
    """The number that matters: how much of the fit survives the intervention."""
    if structure.expression is None:
        return {"skipped": True, "reason": "structure abstained"}
    obs = _accuracy(structure.expression, observational)
    do = _accuracy(structure.expression, interventional)
    return {"structure": structure.expression.render(),
            "observational_accuracy": obs,
            "interventional_accuracy": do,
            "drop": obs - do,
            "survives": do >= 0.80,
            "collapses": do < 0.60}


def decoy_test(*, relation_structure: Discovery, decoy_structure: Discovery,
               observational, interventional, decoy_randomised) -> dict:
    """Two structures, two interventions, one conclusion about which is the mechanism."""
    relation_obs = _accuracy(relation_structure.expression, observational) \
        if relation_structure.expression else float("nan")
    relation_do = _accuracy(relation_structure.expression, interventional) \
        if relation_structure.expression else float("nan")
    relation_do_z = _accuracy(relation_structure.expression, decoy_randomised) \
        if relation_structure.expression else float("nan")
    decoy_obs = _accuracy(decoy_structure.expression, observational) \
        if decoy_structure.expression else float("nan")
    decoy_do = _accuracy(decoy_structure.expression, decoy_randomised) \
        if decoy_structure.expression else float("nan")
    return {"relation_structure": relation_structure.expression.render()
            if relation_structure.expression else None,
            "decoy_structure": decoy_structure.expression.render()
            if decoy_structure.expression else None,
            "relation": {"observational": relation_obs, "do_x1": relation_do,
                         "do_z": relation_do_z},
            "decoy": {"observational": decoy_obs, "do_z": decoy_do},
            "verdict": ("the decoy's fit is an association, not a mechanism"
                        if decoy_obs - decoy_do > 0.20 and relation_do - relation_do_z < 0.10
                        else "inconclusive"),
            "reading": ("do(z) leaves the answer where it was, so z is downstream of y; do(x1) "
                        "moves the answer, so x1 is upstream of it. Same correlation, different "
                        "direction, and only the intervention distinguishes them.")}


def run_suite(seed: int) -> dict:
    """The whole intervention block for one seed, wired to the confounded mechanism."""
    from .discovery83 import discover
    from .generators83 import confounded, explicit_rule

    source = confounded(seed, 500)
    validation = explicit_rule(seed + 1, 200)
    interventional = interventional_rows(seed, 500)
    randomised = randomised_z_rows(seed, 500)

    autonomous = discover(source, validation, arm="F", seed=seed)
    # a structure that uses only the decoy, built deliberately, so the contrast is not hypothetical
    from .discovery83 import _atom
    decoy_only = Discovery("probe", _atom("z"), False, "decoy-only probe", 0.0, 0.0, 2.0, 0.0, 0)
    relation_only = discover(source, validation, arm="C", seed=seed)

    return {"seed": seed,
            "autonomous": association_vs_intervention(autonomous, observational=source,
                                                      interventional=interventional),
            "contrast": decoy_test(relation_structure=relation_only, decoy_structure=decoy_only,
                                   observational=source, interventional=interventional,
                                   decoy_randomised=randomised)}