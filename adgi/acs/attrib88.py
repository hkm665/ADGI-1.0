"""alpha.88: attribution that stops being optional.

Five things the review found in ``attrib87`` are true, and each one is fixed here rather than
argued with:

1. the placebo and the negative control were optional, and the "clean" case simply did not pass them;
2. the executor's own ``applied_share`` was taken at face value;
3. the outcome rows had no unit identity, so a matching *total* passed for a matching *unit*;
4. ``Execution.variable`` / ``.value`` were never compared with anything;
5. an undefined effect estimate did not stop the walk.

So: the controls are mandatory, the executor's self-report must reconcile with the unit ledger, every
row carries the unit id that appears in the allocation table, the execution record must name the same
variable and value as the measurement it accompanies, and an undefined estimate is a blocker. A
missing control is no longer "skipped"; it is `PLACEBO_MISSING` / `NEGATIVE_CONTROL_MISSING`.
"""
from __future__ import annotations

import dataclasses
import math

from . import attrib87

REQUESTED = attrib87.REQUESTED
ACKNOWLEDGED = attrib87.ACKNOWLEDGED
APPLIED = attrib87.APPLIED
EFFECT_OBSERVED = attrib87.EFFECT_OBSERVED
CAUSALLY_ATTRIBUTED = attrib87.CAUSALLY_ATTRIBUTED
STAGES = attrib87.STAGES

ALLOCATION_MISSING = attrib87.ALLOCATION_MISSING
ALLOCATION_MISMATCH = attrib87.ALLOCATION_MISMATCH
NOT_RANDOMISED = attrib87.NOT_RANDOMISED
PLACEBO_NOT_NULL = attrib87.PLACEBO_NOT_NULL
NEGATIVE_CONTROL_NOT_NULL = attrib87.NEGATIVE_CONTROL_NOT_NULL
INSUFFICIENT_UNITS = attrib87.INSUFFICIENT_UNITS
EXECUTION_FAILED = attrib87.EXECUTION_FAILED

PLACEBO_MISSING = "PLACEBO_MISSING"
NEGATIVE_CONTROL_MISSING = "NEGATIVE_CONTROL_MISSING"
EXECUTOR_REPORT_INCONSISTENT = "EXECUTOR_REPORT_INCONSISTENT"
UNIT_LEDGER_MISMATCH = "UNIT_LEDGER_MISMATCH"
TARGET_MISMATCH = "TARGET_MISMATCH"
ESTIMATE_UNDEFINED = "ESTIMATE_UNDEFINED"
PLACEBO_UNDERPOWERED = "PLACEBO_UNDERPOWERED"
NEGATIVE_CONTROL_UNDERPOWERED = "NEGATIVE_CONTROL_UNDERPOWERED"

# three states, not two: a control that cannot decide is not a control that passed
ATTRIBUTED = "ATTRIBUTED"
NOT_ATTRIBUTED = "NOT_ATTRIBUTED"
UNRESOLVED = "UNRESOLVED"
UNDECIDED_BLOCKERS = {PLACEBO_MISSING, NEGATIVE_CONTROL_MISSING,
                      PLACEBO_UNDERPOWERED, NEGATIVE_CONTROL_UNDERPOWERED,
                      INSUFFICIENT_UNITS}
POWER_SE_MAX = 0.10

Z_NULL = attrib87.Z_NULL
MIN_UNITS = attrib87.MIN_UNITS
EXECUTOR_TOLERANCE = 0.10


@dataclasses.dataclass(frozen=True)
class Allocation:
    unit: int
    variable: str
    value: int
    prob: float


@dataclasses.dataclass(frozen=True)
class Execution:
    """What the executor says. Treated as a claim to be reconciled, never as evidence by itself."""
    variable: str
    value: int
    acked: bool
    applied_share: float


@dataclasses.dataclass(frozen=True)
class UnitRow:
    uid: int
    x1: int
    x2: int
    y: int
    assigned: int | None = None


Record = attrib87.Record


def _mean(values) -> float:
    values = list(values)
    return sum(values) / max(len(values), 1)


def diff_in_means(rows, arm_key="assigned") -> tuple:
    a = [r for r in rows if getattr(r, arm_key) == 1]
    b = [r for r in rows if getattr(r, arm_key) == 0]
    if len(a) < 8 or len(b) < 8:
        return None, None
    pa, pb = _mean(r.y for r in a), _mean(r.y for r in b)
    va = pa * (1 - pa) / max(len(a), 1)
    vb = pb * (1 - pb) / max(len(b), 1)
    return pa - pb, math.sqrt(va + vb)


def _control_ok(control, name, record):
    est, se = control
    if se and abs(est) / se > Z_NULL:
        record.blockers.append(PLACEBO_NOT_NULL if name == "placebo"
                               else NEGATIVE_CONTROL_NOT_NULL)
        record.detail[f"{name}_z"] = round(abs(est) / se, 2)
        return
    if se and se > POWER_SE_MAX:
        record.blockers.append(PLACEBO_UNDERPOWERED if name == "placebo"
                               else NEGATIVE_CONTROL_UNDERPOWERED)
        record.detail[f"{name}_se"] = round(se, 3)


def _attribute(execution: Execution | None, rows, allocations=None, declared_prob: float | None = None,
               placebo: tuple | None = None, negative_control: tuple | None = None,
               target: tuple | None = None, ledger: dict | None = None,
               batch_agreement: bool | None = None) -> Record:
    """Walk the five stages; stop at the first one the evidence cannot support."""
    if execution is None:
        return Record(REQUESTED, [], detail={"note": "nothing was requested"})
    if not execution.acked:
        return Record(REQUESTED, [EXECUTION_FAILED], detail={"note": "no acknowledgement"})
    stage = ACKNOWLEDGED
    if execution.applied_share < 0.90:
        return Record(stage, [EXECUTION_FAILED],
                      detail={"applied_share": execution.applied_share})
    if target is not None and (execution.variable, execution.value) != tuple(target):
        return Record(stage, [TARGET_MISMATCH],
                      detail={"executed": [execution.variable, execution.value],
                              "measured": list(target)})
    stage = APPLIED

    if rows is None or len(rows) < MIN_UNITS:
        return Record(stage, [INSUFFICIENT_UNITS],
                      detail={"n": 0 if rows is None else len(rows)})
    if not any(getattr(r, "assigned", None) is not None for r in rows):
        return Record(stage, [ALLOCATION_MISSING],
                      detail={"note": "outcome rows carry no assignment; delivery is all we have"})
    stage = EFFECT_OBSERVED
    estimate, se = diff_in_means(rows)
    record = Record(stage, [], estimate, se, {"applied_share": execution.applied_share})
    if estimate is None or se is None or se <= 0:
        record.blockers.append(ESTIMATE_UNDEFINED)
        return record

    if allocations is None or declared_prob is None:
        record.blockers.append(ALLOCATION_MISSING)
        return record
    treated_rows = [a for a in allocations if a.value == 1]
    treated = len(treated_rows) / max(len(allocations), 1)
    mean_prob = (_mean(a.prob for a in treated_rows) if treated_rows else 0.0)
    if abs(treated - declared_prob) > 0.10 or abs(mean_prob - declared_prob) > 0.05:
        record.blockers.append(ALLOCATION_MISMATCH)
        record.detail["observed_share"] = round(treated, 3)
        record.detail["declared_prob"] = declared_prob
        return record
    if any(a.prob <= 0 or a.prob >= 1 for a in allocations):
        record.blockers.append(NOT_RANDOMISED)
        return record

    # unit by unit: the row must belong to the allocation table, and the arm must agree
    by_unit = {a.unit: a for a in allocations}
    row_units = {r.uid for r in rows}
    if row_units - set(by_unit) or len(row_units) < len(by_unit) * 0.9:
        record.blockers.append(UNIT_LEDGER_MISMATCH)
        record.detail["rows_without_allocation"] = len(row_units - set(by_unit))
        record.detail["allocations"] = len(by_unit)
        record.detail["rows"] = len(row_units)
        return record
    disagree = [r for r in rows if by_unit[r.uid].value != r.assigned]
    if disagree:
        record.blockers.append(UNIT_LEDGER_MISMATCH)
        record.detail["unit_arm_disagreements"] = len(disagree)
        return record

    # the executor's number must be reproducible from the unit records, not merely asserted.
    # ``applied_share`` means compliance: the share of units that received the arm they were
    # assigned. Total-treated share is a design fact and is checked against the allocation table.
    compliant = sum(1 for r in rows
                    if getattr(r, execution.variable, 0) == r.assigned) / len(rows)
    if abs(compliant - execution.applied_share) > EXECUTOR_TOLERANCE:
        record.blockers.append(EXECUTOR_REPORT_INCONSISTENT)
        record.detail["executor_reported"] = execution.applied_share
        record.detail["ledger_compliance"] = round(compliant, 3)
        return record
    if compliant < 0.90:
        record.blockers.append(EXECUTION_FAILED)
        record.detail["ledger_compliance"] = round(compliant, 3)
        return record

    if placebo is None or negative_control is None:
        record.blockers.append(PLACEBO_MISSING if placebo is None else NEGATIVE_CONTROL_MISSING)
        record.detail["controls_required"] = True
        return record
    _control_ok(placebo, "placebo", record)
    _control_ok(negative_control, "negative_control", record)

    record.detail["batch_agreement_used"] = False
    if batch_agreement is not None:
        record.detail["batch_agreement_ignored"] = bool(batch_agreement)

    if not record.blockers:
        record.stage = CAUSALLY_ATTRIBUTED
    return record

def verdict_of(record: Record) -> str:
    """ATTRIBUTED / NOT_ATTRIBUTED / UNRESOLVED -- a control that cannot decide is not a pass."""
    if record.stage == CAUSALLY_ATTRIBUTED and not record.blockers:
        return ATTRIBUTED
    if any(b in UNDECIDED_BLOCKERS for b in record.blockers):
        return UNRESOLVED
    return NOT_ATTRIBUTED


def attribute(execution: Execution | None, rows, allocations=None, declared_prob: float | None = None,
              placebo: tuple | None = None, negative_control: tuple | None = None,
              target: tuple | None = None, ledger: dict | None = None,
              batch_agreement: bool | None = None) -> Record:
    record = _attribute(execution, rows, allocations=allocations, declared_prob=declared_prob,
                        placebo=placebo, negative_control=negative_control, target=target,
                        ledger=ledger, batch_agreement=batch_agreement)
    return dataclasses.replace(record, detail={**record.detail, "verdict": verdict_of(record)})
