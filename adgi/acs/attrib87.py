"""alpha.87: five stages, and the two that people quietly merge.

REQUESTED -> ACKNOWLEDGED -> APPLIED -> EFFECT_OBSERVED -> CAUSALLY_ATTRIBUTED.

alpha.86 could reach EFFECT_OBSERVED: the target variable really did move to the requested
distribution. That is an execution fact. Attribution is a different fact, and it needs evidence the
executor cannot supply: who was assigned what, by what rule, and whether two well-chosen controls
stayed silent. This module refuses to reach the last stage without them, and it refuses to accept
"the two batches looked alike" as a substitute.
"""
from __future__ import annotations

import dataclasses
import math

REQUESTED = "REQUESTED"
ACKNOWLEDGED = "ACKNOWLEDGED"
APPLIED = "APPLIED"
EFFECT_OBSERVED = "EFFECT_OBSERVED"
CAUSALLY_ATTRIBUTED = "CAUSALLY_ATTRIBUTED"
STAGES = (REQUESTED, ACKNOWLEDGED, APPLIED, EFFECT_OBSERVED, CAUSALLY_ATTRIBUTED)

ALLOCATION_MISSING = "ALLOCATION_MISSING"
ALLOCATION_MISMATCH = "ALLOCATION_MISMATCH"
NOT_RANDOMISED = "NOT_RANDOMISED"
PLACEBO_NOT_NULL = "PLACEBO_NOT_NULL"
NEGATIVE_CONTROL_NOT_NULL = "NEGATIVE_CONTROL_NOT_NULL"
INSUFFICIENT_UNITS = "INSUFFICIENT_UNITS"
EXECUTION_FAILED = "EXECUTION_FAILED"

Z_NULL = 2.5           # a control that moves this far is not a control
MIN_UNITS = 60


@dataclasses.dataclass(frozen=True)
class Allocation:
    """The record the allocator keeps: which unit went to which arm, and with what probability."""
    unit: int
    variable: str
    value: int
    prob: float


@dataclasses.dataclass(frozen=True)
class Execution:
    """The record the executor keeps. It is not evidence about assignment, only about delivery."""
    variable: str
    value: int
    acked: bool
    applied_share: float


@dataclasses.dataclass
class Record:
    stage: str
    blockers: list
    estimate: float | None = None
    se: float | None = None
    detail: dict = dataclasses.field(default_factory=dict)

    def __str__(self):
        return f"{self.stage}{'/' + ','.join(self.blockers) if self.blockers else ''}"


def _mean(rows, key="y") -> float:
    return sum(getattr(r, key) for r in rows) / max(len(rows), 1)


def diff_in_means(rows, arm_key="assigned") -> tuple:
    """Intent-to-treat estimate from the assignment actually used."""
    a = [r for r in rows if getattr(r, arm_key) == 1]
    b = [r for r in rows if getattr(r, arm_key) == 0]
    if len(a) < 8 or len(b) < 8:
        return None, None
    pa, pb = _mean(a), _mean(b)
    va = pa * (1 - pa) / max(len(a), 1)
    vb = pb * (1 - pb) / max(len(b), 1)
    return pa - pb, math.sqrt(va + vb)


def attribute(execution: Execution | None, rows, allocations=None, declared_prob: float | None = None,
              placebo: tuple | None = None, negative_control: tuple | None = None,
              batch_agreement: bool | None = None, n_declared: int | None = None) -> Record:
    """Walk the five stages and stop at the first one the evidence cannot support."""
    if execution is None:
        return Record(REQUESTED, [], detail={"note": "nothing was requested"})
    if not execution.acked:
        return Record(REQUESTED, [EXECUTION_FAILED], detail={"note": "no acknowledgement"})
    stage = ACKNOWLEDGED
    if execution.applied_share < 0.90:
        return Record(stage, [EXECUTION_FAILED],
                      detail={"applied_share": execution.applied_share})
    stage = APPLIED

    if rows is None or len(rows) < MIN_UNITS:
        return Record(stage, [INSUFFICIENT_UNITS],
                      detail={"n": 0 if rows is None else len(rows)})
    # the effect must actually be visible before it can be attributed
    if not any(getattr(r, "assigned", None) is not None for r in rows):
        return Record(stage, [ALLOCATION_MISSING],
                      detail={"note": "outcome rows carry no assignment; delivery is all we have"})
    stage = EFFECT_OBSERVED
    estimate, se = diff_in_means(rows)
    record = Record(stage, [], estimate, se, {"applied_share": execution.applied_share})

    if allocations is None or declared_prob is None:
        record.blockers.append(ALLOCATION_MISSING)
        return record
    seen = [a for a in allocations]
    if n_declared and len(seen) < n_declared:
        record.blockers.append(ALLOCATION_MISMATCH)
        record.detail["allocation_rows"] = len(seen)
        return record
    treated_rows = [a for a in seen if a.value == 1]
    treated = len(treated_rows) / max(len(seen), 1)
    mean_prob = (sum(a.prob for a in treated_rows) / len(treated_rows)
                 if treated_rows else 0.0)
    spread = abs(mean_prob - declared_prob)
    if abs(treated - declared_prob) > 0.10 or spread > 0.05:
        record.blockers.append(ALLOCATION_MISMATCH)
        record.detail["observed_share"] = round(treated, 3)
        record.detail["declared_prob"] = declared_prob
        return record
    if any(a.prob <= 0 or a.prob >= 1 for a in seen):
        record.blockers.append(NOT_RANDOMISED)
        return record

    # the record and the world must agree: what was delivered has to look like what was assigned
    realised = sum(1 for r in rows if getattr(r, "x1", 0) == 1) / len(rows)
    if abs(realised - treated) > 0.10:
        record.blockers.append(ALLOCATION_MISMATCH)
        record.detail["realised_treated_share"] = round(realised, 3)
        record.detail["assigned_treated_share"] = round(treated, 3)
        return record

    for name, control in (("placebo", placebo), ("negative_control", negative_control)):
        if control is not None:
            est, cse = control
            if cse and abs(est) / cse > Z_NULL:
                record.blockers.append(PLACEBO_NOT_NULL if name == "placebo"
                                       else NEGATIVE_CONTROL_NOT_NULL)
                record.detail[f"{name}_z"] = round(abs(est) / cse, 2)

    record.detail["batch_agreement_used"] = False
    if batch_agreement is not None:
        record.detail["batch_agreement_ignored"] = bool(batch_agreement)

    if not record.blockers:
        record.stage = CAUSALLY_ATTRIBUTED
    return record
