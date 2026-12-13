"""Every unit a decision consumed, in its own unit, without silently converting one into another.

alpha.84's G6 compared "cost to identify" across arms that identified different numbers of tasks.
That comparison is biased by construction: an arm that gives up early only pays for its successes,
so the cheapest arm can be the one that understood the least. The review caught this. The fix is to
charge everything to every task and report the totals.

Units are kept apart on purpose:

    experiment   priced by the scenario (this is the only "money")
    retry        same price as the experiment it repeats
    computation  candidate evaluations x a fixed rate
    revision     one unit per registry event
    verification one unit per fresh batch used to check a claim

No conversion to bits, and no conversion between these, unless a number is explicitly labelled a
weighted total and the weights are pre-registered.
"""
from __future__ import annotations

import dataclasses

COMPUTE_RATE = 0.002      # per candidate evaluated against one batch
REVISION_RATE = 1.0       # per registry event
VERIFY_RATE = 0.5         # per fresh verification batch


@dataclasses.dataclass
class CostLedger:
    experiment: float = 0.0
    retry: float = 0.0
    computation: float = 0.0
    revision: float = 0.0
    verification: float = 0.0

    def charge_experiment(self, price: float, retry: bool = False) -> None:
        if retry:
            self.retry += price
        else:
            self.experiment += price

    def charge_computation(self, candidates: int, batches: int = 1) -> None:
        self.computation += COMPUTE_RATE * max(candidates, 0) * max(batches, 0)

    def charge_revision(self, events: int = 1) -> None:
        self.revision += REVISION_RATE * events

    def charge_verification(self, batches: int = 1) -> None:
        self.verification += VERIFY_RATE * batches

    @property
    def total(self) -> float:
        return (self.experiment + self.retry + self.computation + self.revision
                + self.verification)

    def as_dict(self) -> dict:
        return {"experiment": round(self.experiment, 4), "retry": round(self.retry, 4),
                "computation": round(self.computation, 4), "revision": round(self.revision, 4),
                "verification": round(self.verification, 4), "total": round(self.total, 4)}


def summarise(episodes: list[dict], weights: dict | None = None) -> dict:
    """Aggregate over *all* tasks, never only the successes.

    ``cost_per_correct`` divides total cost by correct identifications, which is the number that
    actually reflects "what did a right answer cost me", and it is reported next to the
    success-only mean so the two can be compared rather than confused.
    """
    weights = weights or {"correct": 1.0, "wrong": -1.0, "abstain": 0.0, "cost": 0.15}
    total_cost = sum(e["cost"]["total"] for e in episodes)
    correct = sum(1 for e in episodes if e["outcome"] == "correct")
    wrong = sum(1 for e in episodes if e["outcome"] == "wrong")
    abstain = sum(1 for e in episodes if e["outcome"] == "abstain")
    exhausted = sum(1 for e in episodes if e["budget_exhausted"])
    successes = [e for e in episodes if e["outcome"] == "correct"]
    utility = (weights["correct"] * correct + weights["wrong"] * wrong
               + weights["abstain"] * abstain - weights["cost"] * total_cost) / max(len(episodes), 1)
    return {
        "tasks": len(episodes),
        "correct": correct, "wrong": wrong, "abstain": abstain,
        "correct_rate": correct / len(episodes),
        "wrong_rate": wrong / len(episodes),
        "abstain_rate": abstain / len(episodes),
        "total_cost": round(total_cost, 4),
        "mean_cost": round(total_cost / len(episodes), 4),
        "cost_per_correct": round(total_cost / correct, 4) if correct else None,
        "success_only_mean_cost": (round(sum(e["cost"]["total"] for e in successes) /
                                         len(successes), 4) if successes else None),
        "budget_exhausted": exhausted,
        "budget_exhausted_rate": exhausted / len(episodes),
        "wasted_budget_share": round(sum(e["cost"]["total"] for e in episodes
                                         if e["outcome"] != "correct") / total_cost, 4)
        if total_cost else 0.0,
        "decision_utility": round(utility, 4),
        "weights": weights,
    }