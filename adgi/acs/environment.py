"""A deliberately small selection environment: which unlabelled row should be asked next.

Everything here exists so that the three selection signals have something real to compete
over, and so that the competition can be scored on data the signals never see.

* The label is a function of the two-dimensional cell (frame, subject class). One hypothesis
  -- the diagonal -- is true. The others are plausible rules over the same features: the
  anti-diagonal, one row, one column, a constant, and an index-parity rule that is pure
  coincidence.
* A query reveals one row's label. The learner keeps a posterior over hypotheses by counting
  violations, so a query is worth something exactly when it changes that posterior.
* Utility is accuracy on an independent test set, computed after the query budget is spent.
  A signal never touches it.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))


def _table_rule(pattern: str):
    """A hypothesis that assigns one label to each of the four cells.

    The hypothesis space is the *whole* space of such assignments -- sixteen of them -- because
    anything smaller would be a space we chose after knowing the answer. With this space, a
    cell that is never observed leaves exactly two hypotheses alive for every other cell, and
    no amount of queries elsewhere can separate them. That is what makes the choice of query
    a decision rather than a formality.
    """
    table = {cell: int(bit) for cell, bit in zip(CELLS, pattern)}

    def rule(row: dict) -> int:
        return table[(row["frame"], row["subject"])]

    rule.__name__ = f"cell_{pattern}"
    return rule


HYPOTHESES: dict[str, Callable[[dict], int]] = {
    f"cell_{p}": _table_rule(p) for p in (format(i, "04b") for i in range(16))
}
TRUE_RULE = "cell_1001"          # the diagonal, in cell order (00)(01)(10)(11)
NOISE = 0.08


def make_row(frame: int, subject: int, obj: int) -> dict:
    return {"frame": frame, "subject": subject, "object": obj}


# Cells are not equally available. The evidence that separates the diagonal from a one-row
# rule lives almost entirely in one rare cell, which is what makes the choice of query matter:
# a strategy that never looks there cannot tell the two apart no matter how many queries it
# spends. The test set stays uniform, so the rare cell is small in the data and decisive in
# the hypothesis space.
POOL_CELL_COUNTS = {(0, 0): 15, (0, 1): 15, (1, 0): 16, (1, 1): 2}


def make_pool(seed: int, noise: float = NOISE, rule: str = TRUE_RULE,
              counts: dict | None = None) -> list[dict]:
    """The candidate pool, with the discriminating cell present but scarce.

    Two rows out of forty-eight carry the bit that separates the diagonal from its neighbours.
    A strategy that spends its queries on the crowded cells never sees it; that is a real
    choice, not a formality, and it is why the pool is built this way rather than sampled.
    """
    counts = counts or POOL_CELL_COUNTS
    rng = random.Random(seed)
    rows = []
    for (frame, subject), count in counts.items():
        for _ in range(count):
            row = {"frame": frame, "subject": subject, "object": rng.randrange(20)}
            row["y"] = HYPOTHESES[rule](row)
            if rng.random() < noise:
                row["y"] = 1 - row["y"]
            rows.append(row)
    rng.shuffle(rows)
    return rows


def _draw_cell(rng, weights):
    r = rng.random()
    upto = 0.0
    for cell, weight in weights.items():
        upto += weight
        if r <= upto:
            return cell
    return (1, 1)


def make_corpus(n: int, seed: int, noise: float = NOISE, rule: str = TRUE_RULE,
                cell_weights=None) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        if cell_weights is None:
            frame, subject = rng.randrange(2), rng.randrange(2)
        else:
            frame, subject = _draw_cell(rng, cell_weights)
        obj = rng.randrange(20)
        row = make_row(frame, subject, obj)
        row["y"] = HYPOTHESES[rule](row)
        if rng.random() < noise:
            row["y"] = 1 - row["y"]
        rows.append(row)
    return rows


@dataclass
class State:
    """What the learner knows: observations, and a posterior over hypotheses."""

    observed: list[dict] = field(default_factory=list)
    temperature: float = 0.5

    def violations(self) -> dict[str, int]:
        out = {name: 0 for name in HYPOTHESES}
        for row in self.observed:
            for name, rule in HYPOTHESES.items():
                if rule(row) != row["y"]:
                    out[name] += 1
        return out

    def weights(self) -> dict[str, float]:
        v = self.violations()
        raw = {name: math.exp(-count / self.temperature) for name, count in v.items()}
        total = sum(raw.values())
        return {name: w / total for name, w in raw.items()}

    def map_hypothesis(self) -> str:
        v = self.violations()
        return min(v.items(), key=lambda kv: (kv[1], kv[0]))[0]

    def predict(self, row: dict, hypothesis: str | None = None) -> int:
        return HYPOTHESES[hypothesis or self.map_hypothesis()](row)

    def predictive(self, row: dict) -> dict[int, float]:
        w = self.weights()
        p1 = sum(w[name] for name, rule in HYPOTHESES.items() if rule(row) == 1)
        return {1: p1, 0: 1.0 - p1}

    def add(self, row: dict) -> None:
        self.observed.append(row)

    def copy(self) -> "State":
        return State(observed=list(self.observed), temperature=self.temperature)


def accuracy(state: State, rows: list[dict], hypothesis: str | None = None) -> float:
    if not rows:
        return 0.0
    name = hypothesis or state.map_hypothesis()
    hits = sum(1 for row in rows if HYPOTHESES[name](row) == row["y"])
    return hits / len(rows)


def posterior_hypothesis_entropy(state: State) -> float:
    w = state.weights()
    return -sum(p * math.log2(p) for p in w.values() if p > 0)


class Experiment:
    """One run of one selection strategy at one budget, on one seed."""

    def __init__(self, registration, seed: int, candidates: int = 32, test_rows: int = 200,
                 rows: list[dict] | None = None, pool_override: list[dict] | None = None,
                 pre_observations: list[dict] | None = None,
                 counts: dict | None = None, rule: str = TRUE_RULE):
        self.registration = registration
        self.seed = seed
        rng = random.Random(seed * 7919 + 13)
        if rows is None:
            self.pool = make_pool(seed * 31 + 1, rule=rule, counts=counts)
            self.test = make_corpus(test_rows, seed * 97 + 5, rule=rule)
        else:                                   # a manipulated corpus, split once
            shuffled = list(rows)
            rng.shuffle(shuffled)
            self.pool = shuffled[:candidates]
            self.test = shuffled[candidates:candidates + test_rows]
        if pool_override is not None:
            self.pool = list(pool_override)
        self.pre_observations = list(pre_observations or [])
        self._rng = rng

    def baseline_accuracy(self) -> float:
        return accuracy(State(), self.test)

    def run(self, strategy: Callable, *, budget: int | None = None) -> dict:
        budget = self.registration.budget if budget is None else budget
        state = State()
        for row in self.pre_observations:
            state.add(row)
        ledger = {"scoring_ops": 0, "queries": 0}
        remaining = list(self.pool)
        chosen = []
        for _ in range(budget):
            if not remaining:
                break
            choice = strategy(state, remaining, ledger)
            if choice is None:                      # an honest abstention
                break
            row = remaining.pop(choice)
            chosen.append((row["frame"], row["subject"]))
            state.add(row)
            ledger["queries"] += 1
        acc = accuracy(state, self.test)
        return {"accuracy": acc, "baseline": self.baseline_accuracy(),
                "gain": acc - self.baseline_accuracy(),
                "queries": ledger["queries"], "scoring_ops": ledger["scoring_ops"],
                "cells_asked": chosen,
                "entropy_left": posterior_hypothesis_entropy(state),
                "map": state.map_hypothesis()}