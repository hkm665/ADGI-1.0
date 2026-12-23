"""Pre-registration, statistics, and the gates that stop an experiment from being reported.

The point of this module is procedural, not mathematical. ACS 0.2 can only fail honestly if
the things that decide "passed" cannot be edited after the numbers are seen. Everything the
protocol depends on -- the effect size, the test, the correction, the power floor -- lives in
one immutable object that the runner must accept before it does anything, and every result
travels with the same object attached. A report that was produced under a different
registration is refused rather than merged.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


class ProtocolError(RuntimeError):
    """The protocol was violated. This is not a failed experiment; it is an invalid one."""


class GateBlocked(ProtocolError):
    """A precondition gate did not pass, so the dependent experiment may not be evaluated."""


@dataclass(frozen=True)
class Preregistration:
    """Everything that must be decided before a single number is produced.

    ``delta`` is the minimum effect the result must exceed to count as a mechanism, not the
    smallest effect that happens to be significant. ``weak`` exists so that a real but
    sub-threshold advantage cannot be reported as a pass by accident.
    """

    experiment: str
    delta: float
    delta_rationale: str
    alpha: float = 0.05
    test: str = "bootstrap_ci_lower"
    correction: str = "holm"
    bootstrap_resamples: int = 2000
    seeds: tuple[int, ...] = (11, 23, 37, 41, 53)
    budget: int = 12
    min_effect_for_power: float = 0.01
    registered_on: str = "2026-12-13"

    def __post_init__(self):
        if not 0 < self.delta < 1:
            raise ProtocolError("delta must be a fraction in (0, 1)")
        if not 0 < self.alpha < 0.5:
            raise ProtocolError("alpha must be in (0, 0.5)")
        if len(self.seeds) < 3:
            raise ProtocolError("fewer than three seeds cannot support a distribution")
        if self.budget < 1:
            raise ProtocolError("budget must be positive")
        if self.correction not in ("none", "holm", "bonferroni"):
            raise ProtocolError(f"unknown correction {self.correction!r}")


@dataclass
class Verdict:
    """The only vocabulary a result is allowed to speak."""

    name: str
    status: str                     # passed | weak | failed | invalid | blocked
    delta: float
    point: float | None = None
    lower: float | None = None
    upper: float | None = None
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "delta": self.delta,
                "point": self.point, "ci": [self.lower, self.upper],
                "reason": self.reason, "details": self.details}


def bootstrap_ci(values: Sequence[float], *, resamples: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap over independent units (seeds, not rows)."""
    values = [float(v) for v in values]
    if not values:
        raise ProtocolError("no values to summarise")
    if len(values) == 1:
        return values[0], values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(math.floor((alpha / 2) * resamples))]
    hi = means[int(math.ceil((1 - alpha / 2) * resamples)) - 1]
    return sum(values) / n, lo, hi


def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni over the family of signal-vs-random comparisons."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    rejected_so_far = 0
    for rank, (name, p) in enumerate(items):
        threshold = alpha / (m - rank)
        still = p <= threshold and rejected_so_far == rank
        if still:
            rejected_so_far += 1
        out[name] = {"p": p, "threshold": threshold, "significant": still}
    return out


def bootstrap_p_value(values: Sequence[float], *, centre: float = 0.0,
                      resamples: int = 2000, seed: int = 0) -> float:
    """One-sided p that the mean exceeds ``centre``, by resampling with reflection."""
    values = [float(v) for v in values]
    if not values:
        raise ProtocolError("no values")
    observed = sum(values) / len(values)
    if observed <= centre:
        return 1.0
    rng = random.Random(seed)
    n = len(values)
    shifted = [v - centre for v in values]
    count = 0
    for _ in range(resamples):
        sample = [shifted[rng.randrange(n)] for _ in range(n)]
        if sum(sample) / n <= 0:
            count += 1
    return (count + 1) / (resamples + 1)


def judge(name: str, gains: Iterable[float], registration: Preregistration, *,
          seed: int = 0) -> Verdict:
    """Turn per-seed gains into one of passed / weak / failed."""
    gains = [float(g) for g in gains]
    if len(gains) < 3:
        return Verdict(name, "invalid", registration.delta, reason="fewer than three seeds")
    point, lo, hi = bootstrap_ci(gains, resamples=registration.bootstrap_resamples,
                                 alpha=registration.alpha, seed=seed)
    if lo > registration.delta:
        return Verdict(name, "passed", registration.delta, point, lo, hi,
                       reason="CI lower bound exceeds the pre-registered minimum effect")
    if lo > 0:
        return Verdict(name, "weak", registration.delta, point, lo, hi,
                       reason="advantage is real but below the pre-registered minimum effect")
    return Verdict(name, "failed", registration.delta, point, lo, hi,
                   reason="CI lower bound does not exceed zero")


def power_analysis(sd: float, delta: float, *, alpha: float = 0.05,
                   power: float = 0.8, observed_n: int | None = None) -> dict:
    """How many independent units a design needs before it can detect ``delta`` at all.

    A design whose power at the pre-registered effect is near zero cannot pass, however real
    the mechanism is. Reporting that number is the cheapest way to stop a null result from
    being read as a negative one.
    """
    z_alpha = 1.959963985 if alpha == 0.05 else 2.0
    z_power = {0.8: 0.841621234, 0.9: 1.281551566}.get(power, 0.841621234)
    if delta <= 0 or sd <= 0:
        return {"required_n": None, "note": "effect or variance is zero; power is undefined"}
    n = ((z_alpha + z_power) * sd / delta) ** 2
    out = {"sd": round(sd, 4), "delta": delta, "alpha": alpha, "target_power": power,
           "required_n": int(math.ceil(n)), "formula": "n = ((z_a + z_b) * sd / delta)^2"}
    if observed_n:
        achieved = (z_power * sd / math.sqrt(observed_n)) if observed_n else None
        out["observed_n"] = observed_n
        out["detectable_effect_at_observed_n"] = round(2.8 * sd / math.sqrt(observed_n), 4)
        out["verdict"] = ("underpowered" if out["required_n"] > observed_n else "powered")
        del achieved
    return out


def require(gate: Verdict, *, dependent: str) -> None:
    """A gate that did not pass blocks everything that depends on it."""
    if gate.status != "passed":
        raise GateBlocked(f"{dependent} requires {gate.name} to pass; it is {gate.status} "
                          f"({gate.reason})")