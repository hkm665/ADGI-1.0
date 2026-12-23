"""Reconcile every number in the alpha.86 report against the row-level records.

Run this before believing any total in the report: the report quotes counts, and counts without a
denominator are how two different reports get mistaken for one contradictory one. This script
prints the denominator, then recomputes the table and the utility from ``engine86`` rows only, and
exits non-zero if anything disagrees.

    python3 scripts/reconcile_alpha86.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import engine86, gates86  # noqa: E402

REPORT_UTILITY = {"S": -1.4351, "T": -1.0435, "R": -1.2383, "A85": -1.2685, "F86": 0.0963}
REPORT_COUNTS = {"S": (16, 32, 0), "T": (21, 27, 0), "R": (0, 5, 43),
                 "A85": (21, 27, 0), "F86": (31, 0, 17)}


def main() -> int:
    seeds = gates86.PREREGISTRATION["seeds"]
    tasks = list(engine86.TASKS)
    arms = list(engine86.ARMS)
    rows = gates86.run_matrix()["rows"]

    expected = len(seeds) * len(tasks) * len(arms)
    print(f"denominator: {len(seeds)} seeds x {len(tasks)} tasks x {len(arms)} arms = {expected} "
          f"episodes")
    print(f"rows returned: {len(rows)}")
    problems = []
    if len(rows) != expected:
        problems.append(f"row count {len(rows)} != {expected}")

    per_arm_expected = len(seeds) * len(tasks)
    print(f"\nper-arm denominator: {len(seeds)} seeds x {len(tasks)} tasks = {per_arm_expected} "
          f"episodes\n")
    print(f"{'arm':5s} {'n':>3s} {'correct':>8s} {'wrong':>6s} {'abstain':>8s} "
          f"{'cost':>9s} {'utility':>9s}  matches report")
    for arm in arms:
        subset = [r for r in rows if r["arm"] == arm]
        counts = (sum(r["outcome"] == "correct" for r in subset),
                  sum(r["outcome"] == "wrong" for r in subset),
                  sum(r["outcome"] == "abstain" for r in subset))
        cost = sum(r["cost"]["total"] for r in subset)
        u = gates86.utility(subset)
        ok_counts = counts == REPORT_COUNTS[arm]
        ok_sum = sum(counts) == per_arm_expected
        ok_utility = abs(u - REPORT_UTILITY[arm]) <= 5e-4
        if not (ok_counts and ok_sum and ok_utility):
            problems.append(f"{arm}: counts={counts} sum={sum(counts)} utility={u:.4f}")
        print(f"{arm:5s} {len(subset):3d} {counts[0]:8d} {counts[1]:6d} {counts[2]:8d} "
              f"{cost:9.2f} {u:+9.4f}  {ok_counts and ok_sum and ok_utility}")

    if problems:
        print("\nMISMATCH")
        for line in problems:
            print("  - " + line)
        return 1
    print("\nall totals reconcile against the row-level records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())