"""The three candidate selection orders, plus random, each with an explicit cost.

Each strategy answers one question: given the current state and the remaining unlabelled
rows, which row should be asked next? None of them may look at the test set -- that is
enforced by the interface, which never receives it.

The scoring is separated from the choosing on purpose. `score_*` returns the whole vector, so
that a later audit can ask what a signal *computed* rather than only what it picked; `choose`
is the thin argmax on top. An audit that re-implements the score would be auditing a lookalike.

The costs are counted, not estimated: `scoring_ops` is the number of (candidate, hypothesis)
predictions a strategy performs to rank, and the runner converts it into an equivalent number
of queries so that a signal cannot buy advantage with compute.
"""
from __future__ import annotations

import math
import random
from typing import Callable

from .environment import HYPOTHESES, State, posterior_hypothesis_entropy

Strategy = Callable[[State, list[dict], dict], "int | None"]

# Below this, a ranking difference is numerical noise rather than a reason to act. It exists
# so that "no separable evidence" is representable: without it, the argmax of a flat surface
# would be reported as a decision.
ABSTAIN_TOLERANCE = 1e-3


def score_information(state: State, remaining: list[dict], ledger: dict) -> list[float]:
    """Entropy reduction over the posterior. Depends on the hypothesis weights only."""
    before = posterior_hypothesis_entropy(state)
    scores = []
    for row in remaining:
        p1 = state.predictive(row)[1]
        if p1 <= 0.0 or p1 >= 1.0:
            ledger["scoring_ops"] += len(HYPOTHESES)
            scores.append(0.0)
            continue
        expected = 0.0
        for label, prob in ((1, p1), (0, 1 - p1)):
            probe = state.copy()
            probe.add(dict(row, y=label))
            expected += prob * posterior_hypothesis_entropy(probe)
        ledger["scoring_ops"] += 2 * len(HYPOTHESES)
        scores.append(before - expected)
    return scores


def score_error(state: State, remaining: list[dict], ledger: dict) -> list[float]:
    """Expected reduction of predictive error on the candidate pool's features."""
    witness = list(remaining)

    def expected_error(s: State) -> float:
        total = 0.0
        for row in witness:
            p = s.predictive(row)
            total += 1.0 - max(p[1], p[0])
        return total / max(len(witness), 1)

    current = expected_error(state)
    scores = []
    for row in remaining:
        p1 = state.predictive(row)[1]
        if p1 <= 0.0 or p1 >= 1.0:
            ledger["scoring_ops"] += len(HYPOTHESES)
            scores.append(0.0)
            continue
        expected = 0.0
        for label, prob in ((1, p1), (0, 1 - p1)):
            probe = state.copy()
            probe.add(dict(row, y=label))
            expected += prob * expected_error(probe)
        ledger["scoring_ops"] += 2 * len(HYPOTHESES) * len(witness)
        scores.append(current - expected)
    return scores


def score_compression(state: State, remaining: list[dict], ledger: dict) -> list[float]:
    """Reduction in description length of model-plus-residual under the current posterior."""
    def cost(s: State) -> float:
        weights = s.weights()
        best = max(weights.values())
        violations = min(s.violations().values())
        return -math.log2(max(best, 1e-12)) + violations * 0.05

    current = cost(state)
    scores = []
    for row in remaining:
        p1 = state.predictive(row)[1]
        expected = 0.0
        for label, prob in ((1, p1), (0, 1 - p1)):
            probe = state.copy()
            probe.add(dict(row, y=label))
            expected += prob * cost(probe)
        ledger["scoring_ops"] += 2 * len(HYPOTHESES)
        scores.append(current - expected)
    return scores


SCORERS = {"E_error": score_error, "M_compression": score_compression,
           "I_information": score_information}


def choose(scores: list[float], tolerance: float = ABSTAIN_TOLERANCE) -> int | None:
    if not scores:
        return None
    best = max(range(len(scores)), key=lambda i: scores[i])
    return best if scores[best] > tolerance else None


def _order(scorer):
    def strategy(state: State, remaining: list[dict], ledger: dict) -> int | None:
        return choose(scorer(state, remaining, ledger))
    return strategy


def random_order(state: State, remaining: list[dict], ledger: dict) -> int | None:
    ledger["scoring_ops"] += 1
    return random.Random(len(state.observed) * 131 + len(remaining)).randrange(len(remaining))


error_order = _order(score_error)
mdl_order = _order(score_compression)
info_gain_order = _order(score_information)

STRATEGIES: dict[str, Strategy] = {
    "E_error": error_order,
    "M_compression": mdl_order,
    "I_information": info_gain_order,
    "R_random": random_order,
}

SIGNALS = ("E_error", "M_compression", "I_information")