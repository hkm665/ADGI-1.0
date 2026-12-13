"""Whether the experiment happened is a separate question from what it showed.

alpha.84 inferred "the treatment did not happen" from "the candidate set did not shrink". That
inference is not valid, and the review said so: an experiment that was executed perfectly well can
leave every rival standing, if the rivals happen to predict the same thing under that intervention.
Non-shrinkage has (at least) two causes and one observation cannot tell them apart.

So the execution question gets its own channel. A record on this channel certifies that an action
*occurred*, at a time, with an integrity digest. It says nothing about which hypothesis is right --
that is the whole point, and the separation is what keeps it usable:

    request  --->  executor  --->  rows        (evidence about structure)
                        |
                        +------->  audit ledger (evidence about whether there is evidence)

Three outcomes, and one more that honesty requires:

    EXECUTED_INFORMATIVE    record present, applied, and the survivors shrank
    EXECUTED_UNINFORMATIVE  record present, applied, survivors did not shrink  -> get another design
    EXECUTION_UNKNOWN       no usable record  -> the rows may not be used as interventional evidence
    EXECUTION_FAILED        record present and says the treatment was not applied -> retry

``EXECUTION_UNKNOWN`` is not a failure of the system; it is a failure of the *record*, and the
correct response is to refuse to upgrade a conclusion on evidence whose provenance is unknown.
"""
from __future__ import annotations

import dataclasses
import hashlib
import random

EXECUTED_INFORMATIVE = "EXECUTED_INFORMATIVE"
EXECUTED_UNINFORMATIVE = "EXECUTED_UNINFORMATIVE"
EXECUTION_UNKNOWN = "EXECUTION_UNKNOWN"
EXECUTION_FAILED = "EXECUTION_FAILED"


@dataclasses.dataclass(frozen=True)
class ExecutionRecord:
    action_id: str
    variable: str
    value: int
    applied: bool
    channel: str
    digest: str = ""


class AuditLedger:
    """Independent of the hypothesis machinery by construction: it only ever records actions."""

    def __init__(self, mode: str = "complete", loss: float = 0.0, seed: int = 0):
        if mode not in ("complete", "lossy", "absent"):
            raise ValueError(f"unknown audit mode: {mode}")
        self.mode = mode
        self.loss = loss
        self._records: dict[str, ExecutionRecord] = {}
        self._rng = random.Random(9100 + seed)
        self._head = "genesis"

    def record(self, action_id: str, variable: str, value: int, applied: bool) -> None:
        if self.mode == "absent":
            return
        if self.mode == "lossy" and self._rng.random() < self.loss:
            return
        digest = hashlib.sha256(f"{self._head}|{action_id}|{variable}={value}|{applied}"
                                .encode()).hexdigest()
        self._head = digest
        self._records[action_id] = ExecutionRecord(action_id, variable, value, applied,
                                                   f"ledger:{self.mode}", digest)

    def lookup(self, action_id: str):
        return self._records.get(action_id)

    def issued(self) -> int:
        return len(self._records)

    def verify(self) -> bool:
        return self.mode in ("complete", "lossy")


def classify(record, shrank: bool) -> str:
    """Turn one experiment's outcome into one of the four states.

    ``shrank`` is computed from the data alone; the record is the only thing that can license the
    words "executed" at all.
    """
    if record is None:
        return EXECUTION_UNKNOWN
    if not record.applied:
        return EXECUTION_FAILED
    return EXECUTED_INFORMATIVE if shrank else EXECUTED_UNINFORMATIVE


def may_update(state: str) -> bool:
    """Only an experiment whose execution is certified and which separated something updates."""
    return state == EXECUTED_INFORMATIVE


def may_retry(state: str) -> bool:
    return state == EXECUTION_FAILED


def as_interventional(state: str) -> bool:
    """Whether the rows may be treated as an intervention at all."""
    return state in (EXECUTED_INFORMATIVE, EXECUTED_UNINFORMATIVE)


def statistical_guess(shrank: bool) -> str:
    """What alpha.84 did: read execution status off shrinkage alone. Kept to be measured, not used.

    Shrinkage was taken as proof that the experiment worked (which is usually right), and
    non-shrinkage as proof that it did not (which is the inference the review rejected).
    """
    return EXECUTED_INFORMATIVE if shrank else EXECUTION_UNKNOWN