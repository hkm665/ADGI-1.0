"""Does the structure survive a change of mechanism, and can the system tell the difference between
"the relation still holds" and "the surface still looks the same"?

The second half is the hard half. A frozen structure that keeps predicting well is only evidence of
invariance if the alternative -- the same surface statistics with a different relation -- is also
tested and rejected. So every transfer is classified into one of four outcomes, and two of them are
honest ways to *not* claim invariance:

* ``invariant``       the frozen structure still predicts, and no simpler-consistent rival ties it
* ``underdetermined`` the target mechanism's support cannot separate the frozen structure from a
                      rival: correct answer is "these data do not decide this"
* ``requires_revision`` a rival predicts better -- the relation may still be recoverable, but not in
                      the frozen form
* ``failed``          the frozen structure is at or below the base rate: the mechanism changed

The classification rule is fixed in advance and used unchanged for every mechanism, including the
one deliberately built to be a surface twin of the source.
"""
from __future__ import annotations

import dataclasses

from .discovery83 import Discovery, Expression, build_candidates, base_rate

TOLERANCE = 0.02


def _noise_tolerance(accuracy: float, n: int) -> float:
    """Two standard errors of a binomial proportion: the smallest honest "significantly better"."""
    import math
    p = min(max(accuracy, 1e-6), 1 - 1e-6)
    return max(TOLERANCE, 2.0 * math.sqrt(p * (1 - p) / max(n, 2)))


@dataclasses.dataclass
class Transfer:
    mechanism: str
    accuracy: float
    base_rate: float
    best_rival: str | None
    best_rival_accuracy: float
    equivalents: int
    status: str
    reason: str


def classify(mechanism: str, rows, structure: Discovery) -> Transfer:
    """One rule, applied unchanged everywhere, including to the twin that must not pass.

    "Underdetermined" here means something exact, not a tolerance: two candidates are equivalent if
    they agree on *every cell the target mechanism can emit*. On a mechanism whose support misses a
    corner, that is a real and permanent ambiguity, and calling it invariance would be an overclaim.
    """
    if structure.expression is None:
        return Transfer(mechanism, float("nan"), base_rate(rows), None, float("nan"), 0,
                        "failed", "the source structure abstained; nothing to transfer")
    n = len(rows)
    acc = sum(1 for r in rows if structure.expression.evaluate(r) == r.y) / n
    floor = base_rate(rows)
    tolerance = _noise_tolerance(acc, n)

    cells = sorted({(r.x1, r.x2, r.z) for r in rows})
    frozen_vector = [structure.expression.evaluate(_Cell(*cell)) for cell in cells]
    scored = []
    equivalents = 0
    for candidate in build_candidates():
        vector = [candidate.evaluate(_Cell(*cell)) for cell in cells]
        a = sum(1 for r in rows if candidate.evaluate(r) == r.y) / n
        scored.append((a, candidate))
        if vector == frozen_vector:
            equivalents += 1
    scored.sort(key=lambda pair: (-pair[0], pair[1].description_bits))
    best_acc, best_candidate = scored[0]

    if acc < floor + tolerance:
        status, reason = "failed", f"accuracy {acc:.3f} not above base rate {floor:.3f}"
    elif best_acc > acc + tolerance:
        status = "requires_revision"
        reason = f"rival {best_candidate.render()} reaches {best_acc:.3f} against {acc:.3f}"
    elif equivalents > 1:
        status = "underdetermined"
        reason = (f"{equivalents} structures agree on every cell this mechanism can emit; "
                  "these data cannot decide between them")
    else:
        status, reason = "invariant", "frozen structure predicts and no rival separates from it"

    return Transfer(mechanism, acc, floor,
                    None if best_candidate is structure.expression else best_candidate.render(),
                    best_acc, equivalents, status, reason)


@dataclasses.dataclass(frozen=True)
class _Cell:
    x1: int
    x2: int
    z: int


def transfer_all(structure: Discovery, datasets: dict) -> dict:
    results = [classify(name, rows, structure) for name, rows in datasets.items()]
    by_status = {}
    for r in results:
        by_status.setdefault(r.status, []).append(r.mechanism)
    return {"structure": structure.expression.render() if structure.expression else None,
            "results": [dataclasses.asdict(r) for r in results],
            "by_status": by_status,
            "invariant": by_status.get("invariant", []),
            "underdetermined": by_status.get("underdetermined", []),
            "requires_revision": by_status.get("requires_revision", []),
            "failed": by_status.get("failed", [])}


def false_invariance_check(transfer: dict, truth_changed: str) -> dict:
    """The mechanism whose relation is different must not be reported as invariant."""
    for entry in transfer["results"]:
        if entry["mechanism"] == truth_changed:
            return {"mechanism": truth_changed, "status": entry["status"],
                    "false_invariance": entry["status"] == "invariant",
                    "accuracy": entry["accuracy"], "detail": entry["reason"]}
    return {"mechanism": truth_changed, "missing": True}


def revise(structure: Discovery, mechanism: str, rows, *, arm: str = "F") -> dict:
    """Refit on the mechanism that broke the structure, and keep the before/after trace."""
    from .discovery83 import discover

    replacement = discover(rows, rows, arm=arm)
    before = structure.expression.render() if structure.expression else None
    after = replacement.expression.render() if replacement.expression else None
    return {"mechanism": mechanism, "before": before, "after": after,
            "changed": before != after,
            "recovered": replacement.validation_accuracy,
            "trace": [{"step": "freeze", "structure": before, "scope": "source mechanism"},
                      {"step": "transfer", "structure": before,
                       "scope": f"{mechanism}: relation did not hold"},
                      {"step": "revise", "structure": after,
                       "scope": f"{mechanism}: refitted, previous conclusion downgraded"}],
            "previous_conclusion_downgraded": True}