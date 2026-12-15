"""alpha.88: one path from observation to claim, with attribution standing in the middle of it.

The review's sharpest point was structural, not statistical: alpha.87 ran two prototypes side by
side. ``run_task`` fed intervention measurements straight into the structure search, while the
five-stage attribution lived in a separate suite whose verdict constrained nothing. A system that can
grade evidence but does not have to is not evidence-constrained.

Here there is one path. Every intervention measurement is produced by a simulated executor, carries a
unit ledger, a self-report, a placebo and a negative control, and must reach
``CAUSALLY_ATTRIBUTED`` before the structure search is allowed to see it. A measurement that stops
earlier is *dropped*, and the task's state degrades accordingly -- which is exactly what happens to
``D_broken_executor`` below: the executor's report says 95 percent delivered, the ledger says 40, the
measurement never reaches the search, and a task that used to be scored as CONTRADICTED now scores as
UNDERDETERMINED. That degradation is the demonstration.

A second task, ``D2_contradicted``, keeps the execution honest and the evidence contradictory, so
CONTRADICTED still has a case that reaches it legitimately.
"""
from __future__ import annotations

import dataclasses
import math

from . import attrib88, engine87, infer88, space87 as sp, verify87

IDENTIFIED = infer88.IDENTIFIED
UNDERDETERMINED = infer88.UNDERDETERMINED
MODEL_INCOMPLETE = infer88.MODEL_INCOMPLETE
CONTRADICTED = infer88.CONTRADICTED
INSUFFICIENT_EVIDENCE = infer88.INSUFFICIENT_EVIDENCE

SEEDS = (101, 202, 303, 404, 505, 606, 707, 808)


@dataclasses.dataclass(frozen=True)
class Task88:
    name: str
    truth: str
    allowed: tuple
    expected_state: str
    expected_survivor: str | None
    n_obs: int
    effects: dict                # (variable, value) -> P(y=1) under that intervention, in truth
    baseline: float              # P(y=1) for the untreated arm, in the trial
    self_report: float | None    # what the executor claims it delivered (None: the truth)
    delivered: float             # what the unit ledger actually shows
    placebo: tuple | None
    negative_control: tuple | None
    note: str = ""


def _cells_from(func) -> tuple:
    return tuple(func()[c] for c in sp.CELLS)


_TASKS = {
    "A_separable": Task88(
        "A_separable", "latent_via_x2", ("x1", "x2"), IDENTIFIED, "latent_via_x2", 600,
        {("x1", 1): 0.50, ("x2", 1): 0.98}, 0.30, None, 1.0, (0.01, 0.03), (0.01, 0.03),
        note="clean randomised trials with controls; the only task where both measurements are used"),
    "B_obs_only": Task88(
        "B_obs_only", "latent_via_x2", (), UNDERDETERMINED, None, 600, {}, 0.30, None, 1.0,
        None, None,
        note="no authorised experiment: the answer must stay open"),
    "C_equivalence": Task88(
        "C_equivalence", "latent_proxy_x2", ("x1", "x2"), UNDERDETERMINED, None, 600,
        {("x1", 1): 0.51, ("x2", 1): 0.51}, 0.30, None, 1.0, (0.01, 0.03), (0.01, 0.03),
        note="two structures predict both measurements identically: genuinely equivalent"),
    "D_broken_executor": Task88(
        "D_broken_executor", "latent_via_x2", ("x1",), UNDERDETERMINED, None, 600,
        {("x1", 1): 0.50}, 0.30, 0.95, 0.40, (0.01, 0.03), (0.01, 0.03),
        note="the executor claims 95 percent delivered, the unit ledger shows 40: the measurement "
             "is dropped at attribution and the state degrades from CONTRADICTED to UNDERDETERMINED"),
    "D2_contradicted": Task88(
        "D2_contradicted", "latent_via_x2", ("x1",), CONTRADICTED, None, 600,
        {("x1", 1): 0.10}, 0.30, None, 1.0, (0.01, 0.03), (0.01, 0.03),
        note="honest execution and a clean attribution, but the intervention points the wrong way "
             "and contradicts every structure the observations allow"),
    "E_underpowered": Task88(
        "E_underpowered", "latent_via_x2", ("x1", "x2"), INSUFFICIENT_EVIDENCE, None, 40,
        {("x1", 1): 0.50, ("x2", 1): 0.98}, 0.30, None, 1.0, (0.01, 0.03), (0.01, 0.03),
        note="forty observation rows cannot support the tests"),
    "F_positive": Task88(
        "F_positive", "cause_x1", ("x1",), IDENTIFIED, "cause_x1", 600,
        {("x1", 1): 0.85}, 0.15, None, 1.0, (0.01, 0.03), (0.01, 0.03),
        note="a plain, well-powered truth: the machine must still be able to say yes"),
    "G_parity_margins": Task88(
        "G_parity_margins", "parity_unbalanced", (), MODEL_INCOMPLETE, None, 600, {}, 0.30,
        None, 1.0, None, None,
        note="y = 1[x1 == x2] with independent, unequal margins: outside the declared grammar"),
    "H_parity_extreme": Task88(
        "H_parity_extreme", "parity_unbalanced", (), MODEL_INCOMPLETE, None, 600, {}, 0.30,
        None, 1.0, None, None,
        note="the same parity, further from balanced and less noisy"),
    "J_placebo_moves": Task88(
        "J_placebo_moves", "latent_via_x2", ("x1",), UNDERDETERMINED, None, 600,
        {("x1", 1): 0.50}, 0.30, None, 1.0, (0.12, 0.03), (0.01, 0.03),
        note="a placebo that moves blocks attribution, so the measurement never reaches the search"),
    "L_placebo_underpowered": Task88(
        "L_placebo_underpowered", "latent_via_x2", ("x1",), UNDERDETERMINED, None, 600,
        {("x1", 1): 0.50}, 0.30, None, 1.0, (0.02, 0.30), (0.01, 0.03),
        note="the placebo cannot decide (se 0.30 > 0.10): the measurement is UNRESOLVED, kept out "
             "of the causal search, and must not be promoted to ATTRIBUTED"),
    "K_holdout_threshold": Task88(
        "K_holdout_threshold", "threshold", ("x1",), IDENTIFIED, "threshold", 600,
        {("x1", 1): 0.75}, 0.25, None, 1.0, (0.01, 0.03), (0.01, 0.03),
        note="hold-out task declared for G5: a threshold truth never used in the alpha.87 tasks"),
}

TASKS = tuple(_TASKS)


def _parity_cells(px: float, pb: float, flip: float) -> dict:
    out = {}
    for a in (0, 1):
        for b in (0, 1):
            p1 = (1 - flip) if a == b else flip
            for y in (0, 1):
                out[(a, b, y)] = (px if a else 1 - px) * (pb if b else 1 - pb) * (p1 if y else 1 - p1)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def truth_cells(task: Task88) -> dict:
    if task.truth in ("latent_via_x2", "latent_proxy_x2"):
        return {c: engine87._lc_mediator_cells()[i] for i, c in enumerate(sp.CELLS)}
    if task.truth == "cause_x1":
        return {c: engine87._cause_x1_cells()[i] for i, c in enumerate(sp.CELLS)}
    if task.truth == "threshold":
        table = sp._predict_obs(sp.Structure("threshold", "threshold", 0, sp.Params((0.5,)), 0.0, 2))
        return {c: table[c] for c in sp.CELLS}
    if task.truth == "parity_unbalanced":
        px, pb, flip = (0.85, 0.15, 0.10) if task.name == "G_parity_margins" else (0.90, 0.10, 0.05)
        return _parity_cells(px, pb, flip)
    raise ValueError(task.truth)


def observe(task: Task88, seed: int) -> list:
    return verify87.sample_cells(truth_cells(task), task.n_obs, task.name, seed)


# --------------------------------------------------------------------------------------------------
# a simulated trial, with a ledger the executor cannot edit
# --------------------------------------------------------------------------------------------------
def _draw(state: int, p: float) -> tuple:
    state = (state * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
    return state, ((state >> 11) / float(2 ** 53)) < p


def trial(task: Task88, variable: str, value: int, seed: int, n: int = 240,
          assigned_share: float = 0.5) -> tuple:
    """One randomised trial: allocation table, unit rows, executor claim, controls."""
    p1 = task.effects[(variable, value)]
    base = task.baseline
    state = sp.stable_seed("trial88", task.name, variable, value, seed)
    allocations, rows = [], []
    for uid in range(n):
        state, r = _draw(state, assigned_share)
        arm = 1 if r else 0
        allocations.append(attrib88.Allocation(uid, variable, arm, assigned_share))
        state, got = _draw(state, task.delivered)
        applied = arm if got else 1 - arm
        p_y = base + (p1 - base) * applied
        state, hit = _draw(state, p_y)
        x1 = applied if variable == "x1" else 0
        x2 = applied if variable == "x2" else 0
        rows.append(attrib88.UnitRow(uid, x1, x2, 1 if hit else 0, arm))
    claim = task.self_report if task.self_report is not None else task.delivered
    execution = attrib88.Execution(variable, value, True, claim)
    return allocations, rows, execution


def measure_from_rows(rows, variable: str, value: int) -> dict:
    treated = [r for r in rows if getattr(r, variable, 0) == value]
    p = sum(r.y for r in treated) / max(len(treated), 1)
    se = math.sqrt(max(p * (1 - p), 1e-12) / max(len(treated), 1))
    return {"variable": variable, "value": value, "n": len(treated), "p": p, "se": se}


def attributed_measurements(task: Task88, seed: int) -> tuple:
    """Every measurement must pass attribution before the search sees it."""
    measured, blocked, undecided, audit = {}, {}, {}, {}
    for variable in task.allowed:
        allocations, rows, execution = trial(task, variable, 1, seed)
        record = attrib88.attribute(execution, rows, allocations=allocations,
                                    declared_prob=0.5, placebo=task.placebo,
                                    negative_control=task.negative_control,
                                    target=(variable, 1))
        verdict = record.detail.get("verdict", attrib88.NOT_ATTRIBUTED)
        audit[f"do({variable}=1)"] = {"stage": record.stage, "blockers": record.blockers,
                                      "verdict": verdict}
        if verdict == attrib88.ATTRIBUTED:
            measured[(variable, 1)] = measure_from_rows(rows, variable, 1)
        elif verdict == attrib88.UNRESOLVED:
            # not evidence for, not evidence against: it stays out of the causal search and it is
            # counted, not silently deleted
            undecided[f"do({variable}=1)"] = {"stage": record.stage, "blockers": record.blockers,
                                              "detail": record.detail}
        else:
            blocked[f"do({variable}=1)"] = {"stage": record.stage, "blockers": record.blockers,
                                            "detail": record.detail}
    return measured, blocked, undecided, audit


def run_task(name: str, seed: int = 101) -> dict:
    task = _TASKS[name]
    rows = observe(task, seed)
    measured, blocked, undecided, audit = attributed_measurements(task, seed)
    verdict = infer88.infer(rows, measured, wide=True)
    survivors = [s.key() for s in verdict.survivors]
    correct = verdict.state == task.expected_state
    if task.expected_survivor:
        correct = correct and any(task.expected_survivor in s for s in survivors)
    return {"task": name, "seed": seed, "state": verdict.state,
            "expected_state": task.expected_state, "expected_survivor": task.expected_survivor,
            "correct": correct, "survivors": survivors,
            "measurements_used": [f"do({v}={x})" for (v, x) in measured],
            "measurements_blocked": blocked, "measurements_undecided": undecided,
            "attribution": audit,
            "heldout": verdict.evidence.get("heldout", {}), "note": verdict.notes}


def state_matrix(seeds=SEEDS) -> dict:
    out = {}
    for name in TASKS:
        runs = [run_task(name, s) for s in seeds]
        states = [r["state"] for r in runs]
        out[name] = {
            "expected": _TASKS[name].expected_state,
            "states": states,
            "state_agreement": {s: states.count(s) / len(states) for s in sorted(set(states))},
            "correct_rate": sum(1 for r in runs if r["correct"]) / len(runs),
            "measurements_used": runs[0]["measurements_used"],
            "measurements_blocked": {k: v["blockers"] for k, v in runs[0]["measurements_blocked"].items()},
            "survivors_seed101": runs[0]["survivors"],
            "heldout_seed101": runs[0]["heldout"],
        }
    return out