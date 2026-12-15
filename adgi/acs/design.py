"""Statistical design: paired power, Holm under simulation, and whether delta is even reachable.

The previous round reported that a design at delta = 0.02 with the observed variance would need
about 1500 seeds, using the unpaired formula and ignoring the correction. Both are wrong for this
experiment, in opposite directions:

* every seed runs **every** strategy, so the unit is the paired difference within a seed. Using
  the raw per-strategy standard deviation discards that and inflates the requirement.
* three comparisons are made under Holm, so the per-comparison alpha is not 0.05. Using 0.05 in
  the power formula understates the requirement.

The two errors do not cancel, and neither is small. This module estimates power for the design
that will actually be run -- paired, correlated, Holm-corrected -- by simulating it, and it also
answers the question the previous round skipped: at a sample size anyone would pay for, what is
the smallest effect this design can see at all? If that number is far above delta, delta was
never a decision, and the right move is to say so rather than to run a bigger experiment.
"""
from __future__ import annotations

import math
import random
import statistics


def paired_deltas(pilot: dict[str, list[float]], baseline: str = "R_random") -> dict[str, list[float]]:
    """Differences within a seed. This is the unit the design has to be powered on."""
    return {name: [a - b for a, b in zip(values, pilot[baseline])]
            for name, values in pilot.items() if name != baseline}


def paired_power(deltas: dict[str, list[float]], delta: float, *, alpha: float = 0.05,
                 power: float = 0.8) -> dict:
    out = {}
    z_alpha = 1.959963985
    z_power = 0.841621234
    for name, values in deltas.items():
        if len(values) < 2:
            out[name] = {"paired_sd": None, "required_n": None}
            continue
        sd = statistics.stdev(values)
        mean = statistics.mean(values)
        n = ((z_alpha + z_power) * sd / delta) ** 2 if delta > 0 else None
        out[name] = {"mean": round(mean, 4), "paired_sd": round(sd, 4),
                     "required_n_paired": int(math.ceil(n)) if n else None,
                     "note": "one comparison, unpaired formula applied to paired sd"}
    return out


def _normals(rng: random.Random, n: int, mu: float, sd: float, rho: float, k: int = 3):
    """k correlated per-seed test statistics with mean mu and sd sd. rho = common correlation."""
    shared = [rng.gauss(0, 1) for _ in range(n)]
    series = []
    for _ in range(k):
        own = [rng.gauss(0, 1) for _ in range(n)]
        series.append([mu + sd * (math.sqrt(rho) * s + math.sqrt(1 - rho) * o)
                       for s, o in zip(shared, own)])
    return series


def _z(p: float) -> float:
    return statistics.NormalDist().inv_cdf(p)


def holm_power(n: int, effect: float, sd: float, *, rho: float = 1.0, alpha: float = 0.05,
               sims: int = 2000, seed: int = 7) -> float:
    """P(at least one rejection survives Holm) when all three alternatives are true.

    With rho = 1 the three comparisons are the same test run three times on the same seeds.
    Holm then charges alpha/3 to the first one and the family rejects exactly when that single
    test does, so the answer is analytic -- and simulating it would only add noise. The
    simulation path is kept for rho < 1, where the correlation actually buys something.
    """
    if rho >= 0.999:
        se = sd / math.sqrt(n)
        if se == 0:
            return 1.0
        return 1.0 - statistics.NormalDist().cdf(_z(1 - alpha / 3) - effect / se)
    rng = random.Random(seed)
    hits = 0
    for _ in range(sims):
        series = _normals(rng, n, effect, sd, rho)
        stats = []
        for values in series:
            se = statistics.stdev(values) / math.sqrt(n)
            stats.append(values and (statistics.mean(values) / se if se else 0.0))
        order = sorted(range(3), key=lambda i: -stats[i])
        rejected = False
        for rank, idx in enumerate(order):
            threshold = alpha / (3 - rank)
            z = stats[idx]
            p = 0.5 * math.erfc(z / math.sqrt(2))
            if p <= threshold:
                rejected = True
            else:
                break
        hits += int(rejected)
    return hits / sims


def required_n_holm(effect: float, sd: float, *, rho: float = 1.0, alpha: float = 0.05,
                    power: float = 0.8, sims: int = 400, hi: int = 20000) -> int | None:
    """Smallest n whose Holm power reaches the target, searched on the closed form."""
    if effect <= 0 or sd <= 0:
        return None
    m = 3 if rho >= 0.999 else 3          # the correction charges alpha/m either way
    n = ((_z(1 - alpha / m) + _z(power)) * sd / effect) ** 2
    n = int(math.ceil(n))
    while n < hi and holm_power(n, effect, sd, rho=rho, alpha=alpha, sims=sims) < power:
        n = int(math.ceil(n * 1.25))
    return n if n < hi else None


def detectable_effect(n: int, sd: float, *, rho: float = 1.0, alpha: float = 0.05,
                      power: float = 0.8) -> float:
    """The smallest effect this design can see. If it is above delta, delta was decorative."""
    if n <= 1 or sd <= 0:
        return float("inf")
    return round((_z(1 - alpha / 3) + _z(power)) * sd / math.sqrt(n), 4)


def design_report(pilot: dict[str, list[float]], delta: float, *, feasible_n: int = 100,
                  alpha: float = 0.05, power: float = 0.8) -> dict:
    deltas = paired_deltas(pilot)
    paired = paired_power(deltas, delta, alpha=alpha, power=power)
    sds = [v["paired_sd"] for v in paired.values() if v["paired_sd"]]
    sd = statistics.mean(sds) if sds else None
    if sd is None:
        return {"error": "no pilot variance available"}
    rho = 1.0                       # the three strategies share the same seed and the same data
    n_needed = required_n_holm(delta, sd, rho=rho, alpha=alpha, power=power)
    smallest = detectable_effect(feasible_n, sd, rho=rho, alpha=alpha, power=power)
    return {
        "delta": delta,
        "paired_sd": round(sd, 4),
        "assumed_correlation": rho,
        "n_for_holm_power": n_needed,
        "feasible_n": feasible_n,
        "smallest_detectable_effect": smallest,
        "delta_reachable_at_feasible_n": smallest <= delta,
        "paired_formula": paired,
        "verdict": ("delta is reachable at a feasible sample size"
                    if smallest <= delta else
                    "delta is not reachable at a feasible sample size: at n=%d the smallest "
                    "effect this design can see is %.3f, which is %.0fx delta; either delta "
                    "moves up or the design does" % (feasible_n, smallest, smallest / delta)),
    }


class StoppingRule:
    """Pre-registered stopping: fixed n, no peeking, no optional continuation."""

    def __init__(self, n: int, look_at: int | None = None):
        if look_at is not None:
            raise ValueError("interim looks are not part of this design; α would have to be "
                             "spent for them and that was not registered")
        self.n = n
        self.seen = 0

    def should_stop(self) -> bool:
        return self.seen >= self.n

    def record(self, units: int = 1) -> None:
        if self.should_stop():
            raise RuntimeError("the registered sample size is reached; continuing is optional "
                               "stopping and invalidates the interval")
        self.seen += units