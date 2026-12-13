"""Four stages of evidence, because "the executor said ok" is not an event.

alpha.85 trusted a record that said an action was applied. The review asked the right follow-up:
who writes that record, can the executor forge it, and what if the action was acknowledged but never
took effect? So the chain is split:

    REQUESTED  ->  ACKNOWLEDGED  ->  APPLIED  ->  EFFECT OBSERVED

``ACKNOWLEDGED`` comes from the executor and is therefore forgeable by construction. ``APPLIED``
cannot be read off an acknowledgement at all: it is established only by an *effect witness*, a
channel that looks at the realised distribution of the manipulated variable and nothing else. The
witness never sees the outcome, so it cannot leak which hypothesis is true -- it can only say whether
the world moved the way the request asked.

A batch reached through a forged acknowledgement is not evidence, and the difference between "the
executor lied" and "the treatment failed" is not one the system needs to resolve: both mean the rows
are not interventional evidence.
"""
from __future__ import annotations

import dataclasses
import hashlib

REQUESTED = "REQUESTED"
ACKNOWLEDGED = "ACKNOWLEDGED"
APPLIED = "APPLIED"
EFFECT_OBSERVED = "EFFECT_OBSERVED"


@dataclasses.dataclass(frozen=True)
class Acknowledgement:
    """Issued by the executor. Treat as an unverified claim."""
    action_id: str
    claimed_applied: bool
    digest: str = ""


@dataclasses.dataclass(frozen=True)
class EffectWitness:
    """Issued by a channel that sees only the manipulated column's realised values.

    Scope, stated so it cannot be over-read: this certifies that the manipulated column reached the
    requested distribution. It does **not** certify that the change was caused by this request —
    an environment that drifts on its own, or a common fault that moves the executor and the
    witness together, would satisfy the witness too. Attribution would need a fifth stage
    (``CAUSALLY_ATTRIBUTED``) with a design this version does not have. Until then, a batch that
    passes APPLIED may be used as an executed intervention, and may not be cited as proof that the
    experiment caused what followed.
    """
    action_id: str
    variable: str
    value: int
    realised_share: float          # fraction of rows where the variable actually equals the request
    rows: int


def request_id(task: str, variable: str, value: int, step: int, seed: int) -> str:
    body = f"{task}|{variable}={value}|{step}|{seed}"
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def witness(action_id: str, variable: str, value: int, rows) -> EffectWitness:
    n = len(rows)
    hit = sum(1 for r in rows if getattr(r, variable) == value)
    return EffectWitness(action_id, variable, value, hit / n if n else 0.0, n)


def stage(request_present: bool, ack: Acknowledgement | None, wit: EffectWitness | None,
          threshold: float = 0.90) -> dict:
    """Walk the chain and stop at the first stage that is not established."""
    if not request_present:
        return {"stage": None, "usable_as_intervention": False,
                "reason": "no request was filed; nothing happened"}
    if ack is None:
        return {"stage": REQUESTED, "usable_as_intervention": False,
                "reason": "no acknowledgement reached the requester"}
    if not ack.claimed_applied:
        return {"stage": ACKNOWLEDGED, "usable_as_intervention": False,
                "reason": "the executor acknowledged the request and reported no application"}
    if wit is None:
        return {"stage": ACKNOWLEDGED, "usable_as_intervention": False,
                "reason": "an acknowledgement alone cannot establish that the treatment took "
                          "effect; the executor's word is not a witness"}
    if wit.realised_share < threshold:
        return {"stage": ACKNOWLEDGED, "usable_as_intervention": False,
                "reason": f"the manipulated variable realised the requested value in only "
                          f"{wit.realised_share:.2f} of rows; the treatment did not take effect"}
    return {"stage": EFFECT_OBSERVED, "usable_as_intervention": True,
            "reason": f"the manipulated variable realised the requested value in "
                      f"{wit.realised_share:.2f} of rows"}


def naive_stage(ack: Acknowledgement | None) -> dict:
    """What the previous version did: read the executor's claim as the outcome."""
    if ack is None:
        return {"stage": REQUESTED, "usable_as_intervention": False}
    if ack.claimed_applied:
        return {"stage": APPLIED, "usable_as_intervention": True}
    return {"stage": ACKNOWLEDGED, "usable_as_intervention": False}