"""Cost ledger: what a strategy spent, in two currencies that must both be reported.

A selection advantage bought with extra scoring passes is not a selection advantage, so every
comparison is run twice -- once at equal action count, once at equal total cost. Reporting only
the converted number would hide a different cost structure; reporting only the raw number would
reward the strategy that simply computes more.

The exchange rate is an assumption, so it is stated once, here, and made testable: a reference
unit is one prediction of one hypothesis on one row, and one labelled query is priced at
``ACTION_COST`` reference units. The sensitivity of every conclusion to that price is reported
alongside the conclusions.
"""
from __future__ import annotations

from dataclasses import dataclass

REFERENCE_ACTION_COST = 1.0
ACTION_COST = 1000.0       # one labelled query, priced in hypothesis predictions
VERIFICATION_COST = 1.0
PRICE_SENSITIVITY = (10.0, 1000.0, 100000.0)


@dataclass
class CostLedger:
    strategy: str
    scoring_ops: int = 0
    actions: int = 0
    action_price: float = ACTION_COST

    @property
    def compute_cost(self) -> float:
        return self.scoring_ops * REFERENCE_ACTION_COST

    @property
    def action_cost(self) -> float:
        return self.actions * self.action_price

    @property
    def verification_cost(self) -> float:
        return self.actions * VERIFICATION_COST

    @property
    def total(self) -> float:
        return self.compute_cost + self.action_cost + self.verification_cost

    @property
    def equivalent_actions(self) -> float:
        return self.compute_cost / self.action_price

    def as_dict(self) -> dict:
        return {"strategy": self.strategy, "scoring_ops": self.scoring_ops,
                "actions": self.actions, "action_price": self.action_price,
                "compute_cost": round(self.compute_cost, 2),
                "action_cost": round(self.action_cost, 2),
                "verification_cost": round(self.verification_cost, 2),
                "total": round(self.total, 2),
                "equivalent_actions": round(self.equivalent_actions, 3)}


def cost_matched_budgets(ledgers: dict[str, CostLedger], cap_actions: int) -> dict[str, int]:
    """Actions each strategy can afford if the total spend is held at the dearest strategy's.

    The expensive strategy keeps its action count; the cheap one is allowed to buy more
    actions with the compute it did not need. This is the only way to let the two currencies
    trade off against each other instead of quietly privileging one.
    """
    target = max(ledger.total for ledger in ledgers.values())
    budgets = {}
    for name, ledger in ledgers.items():
        slack = target - ledger.compute_cost
        budgets[name] = max(0, min(cap_actions,
                                   int(slack // (ledger.action_price + VERIFICATION_COST))))
    return budgets


def sensitivity_table(main_gains: dict[str, float], compute: dict[str, float],
                      actions: int) -> list[dict]:
    """Does the ranking survive a different price for a query?"""
    rows = []
    for price in PRICE_SENSITIVITY:
        row = {"action_price": price, "gain_per_cost": {}}
        for name, gain in main_gains.items():
            total = compute.get(name, 0.0) + actions * (price + VERIFICATION_COST)
            row["gain_per_cost"][name] = round(gain / total, 9) if total else None
        ranked = sorted(row["gain_per_cost"].items(), key=lambda kv: -(kv[1] or 0))
        row["best"] = ranked[0][0] if ranked else None
        rows.append(row)
    return rows