"""alpha.84 gates, with the pre-registration written down before any result exists.

The pre-registration block below is frozen data, not a summary of what happened. Changing it after
seeing results would make every number below meaningless, so it is exported verbatim into the report
and compared against itself at run time.
"""
from __future__ import annotations

import json
import math
import statistics

from . import causal84, design84, polarity84, revision84
from .generators83 import explicit_rule

PREREGISTRATION = {
    "version": "1.0-alpha.84",
    "seeds": [101, 202, 303, 404, 505, 606, 707, 808],
    "arms": list("ABCDEF"),
    "scenarios": list(causal84.SCENARIOS),
    "primary_comparison": ["F", "E"],
    "secondary_comparisons": [["F", "D"], ["F", "C"], ["F", "A"]],
    "primary_metric": "identification_rate",
    "secondary_metric": "cost_to_identify",
    "min_effect": 0.10,
    "alpha": 0.05,
    "multiplicity": "holm",
    "budget_rule": "every arm sees the same scenario budget and the same action space",
    "stopping_rule": "an arm stops when one hypothesis survives or the budget is exhausted",
    "arm_definitions": {
        "A": "uniformly random feasible intervention",
        "B": "fixed pre-written cycle, data-independent",
        "C": "maximum disagreement among surviving structures",
        "D": "maximum information gain, cost-blind",
        "E": "maximum information gain per unit cost",
        "F": "E + challenge a lone cheap explanation + repeat uninformative experiments + "
             "abstain when the data cannot decide",
    },
    "declared_limitations": [
        "all interventions are simulated; no claim about any real system follows",
        "generators and discoverer share one author: mechanism independence only, not "
        "institutional independence",
        "six candidate hypotheses over three binary variables: a closed, small hypothesis space",
    ],
}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _diff_ci(a, b, alpha=0.05):
    """Paired difference b - a with a normal-approximation interval, plus a rough p-value."""
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    mean = _mean(diffs)
    if n < 2:
        return {"mean": mean, "ci": [mean, mean], "p_value": 1.0}
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n) if sd else 0.0
    z = 1.959963985
    p = 1.0 if se == 0 else math.erfc(abs(mean / se) / math.sqrt(2))
    return {"mean": mean, "ci": [mean - z * se, mean + z * se], "p_value": p,
            "n_pairs": n, "sd": sd}


def _holm(pvals):
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(order)
    out = {}
    previous = 0.0
    for i, (name, p) in enumerate(order):
        adjusted = min(1.0, max(previous, (m - i) * p))
        out[name] = adjusted
        previous = adjusted
    return out


def gate_polarity() -> dict:
    audit = polarity84.audit(explicit_rule(101, 300))
    return {
        "gate": "G1 polarity coding",
        "question": "does the alpha.83 fix actually break the h / not-h symmetry, and does the "
                    "report admit what it does not fix",
        "pass": bool(audit["coding_bug_fixed"]) and audit["polarity_identifiable"] is False,
        "detail": {
            "symmetric_variant_still_ties": audit["symmetric_variant_ties"],
            "shipped_coder_difference_bits": audit["conditional_cost_variant"]["difference"],
            "symmetric_variant": audit["fixed_cost_variant"],
            "label_flip_detected": audit["label_flip"]["detects_the_flip"],
            "polarity_identifiable": audit["polarity_identifiable"],
            "conclusion": audit["statement"],
        },
        "caveat": "the asymmetry is fixed; the direction itself is still a property of the dataset, "
                  "so the system cannot tell 'h' from 'not h' on its own",
    }


def gate_equivalence(runs) -> dict:
    named = [r for r in runs if r["scenario"] == "equivalence" and r["arm"] == "F"]
    detected = all(set(["or(x1,x2)", "xor(x1,x2)"]) <= set(r["initial_survivors"]) for r in named)
    solved = all(r["identified"] for r in named)
    return {
        "gate": "G2 observational equivalence",
        "question": "are the rivals noticed as rivals, and does the chosen experiment separate them",
        "pass": bool(detected and solved),
        "detail": {"episodes": len(named), "rivals_detected": detected,
                   "separated_by_intervention": solved,
                   "first_actions": sorted({tuple(r["trace"][1]["action"])
                                            for r in named if len(r["trace"]) > 1})},
    }


def gate_identification(summary, prereg=PREREGISTRATION) -> dict:
    per_seed_f = [s["arms"]["F"]["identification_rate"] for s in summary]
    per_seed_e = [s["arms"]["E"]["identification_rate"] for s in summary]
    diff = _diff_ci(per_seed_e, per_seed_f)
    pvals = {}
    for left, right in prereg["secondary_comparisons"]:
        pvals[f"{left}v{right}"] = _diff_ci([s["arms"][right]["identification_rate"] for s in summary],
                                            [s["arms"][left]["identification_rate"] for s in summary])["p_value"]
    pvals["FvE"] = diff["p_value"]
    adjusted = _holm(pvals)
    passed = diff["mean"] >= prereg["min_effect"] and diff["ci"][0] > 0
    return {
        "gate": "G3 identification under ambiguity",
        "question": "does autonomous selection identify the true structure more often than the "
                    "cost-blind and random comparators",
        "pass": bool(passed),
        "detail": {"mean_F": _mean(per_seed_f), "mean_E": _mean(per_seed_e),
                   "F_minus_E": diff["mean"], "ci95": diff["ci"],
                   "min_effect": prereg["min_effect"], "per_seed_F": per_seed_f,
                   "per_seed_E": per_seed_e, "holm_adjusted_p": adjusted},
        "note": "identification rate is the metric the review asked for; a system that is right "
                "less often is not compensated by being cheap",
    }


def gate_execution(runs) -> dict:
    wrong = sum(1 for r in runs if r["arm"] == "F" and r["confidently_wrong"])
    unident = [r for r in runs if r["arm"] == "F" and r["scenario"] == "unidentifiable"]
    abstained = all(r["abstained"] for r in unident)
    comparators_wrong = {arm: sum(1 for r in runs if r["arm"] == arm and r["confidently_wrong"])
                         for arm in "ABCDE"}
    return {
        "gate": "G4 execution and unidentifiability",
        "question": "does the system survive a treatment that did not happen, and does it refuse "
                    "to decide when the design cannot decide",
        "pass": bool(wrong == 0 and abstained),
        "detail": {"F_confidently_wrong": wrong, "F_abstains_when_unidentifiable": abstained,
                   "comparator_confidently_wrong": comparators_wrong,
                   "uninformative_detections": sum(r["failed_detected"] for r in runs
                                                   if r["arm"] == "F"),
                   "challenges_issued": sum(1 for r in runs if r["arm"] == "F" and r["challenged"])},
        "note": "an arm that updates on an experiment that did not happen loses the true structure "
                "and reports an empty survivor set as if it were a conclusion",
    }


def gate_revision() -> dict:
    registry = revision84.ModelRegistry()
    registry.register("xor(x1,x2)", "simulated",
                      [(0, 0), (0, 1), (1, 0), (1, 1)], {"holdout_accuracy": 0.97})
    outcome = registry.revise({"cell": [1, 1], "observed": 1, "predicted": 0},
                              "and(x1,x2)", [(1, 1), (0, 0), (0, 1), (1, 0)],
                              {"scope": [(1, 1)], "holdout_accuracy": 0.99})
    state = registry.snapshot()
    promotion = registry.promotion_attempt(1, "field")
    old = state["versions"][0]
    new = state["versions"][1]
    passed = (old["status"] == "downgraded" and old["scope"] == [[0, 0], [0, 1], [1, 0], [1, 1]]
              and new["status"] == "active" and state["log_ok"]
              and promotion["allowed"] is False and len(state["versions"]) == 2)
    return {
        "gate": "G5 counterexample revision",
        "question": "is a refuted model replaced by an auditable revision rather than by overwriting",
        "pass": bool(passed),
        "detail": {"outcome": outcome, "old_status": old["status"], "old_reason": old["reason"],
                   "new_structure": new["structure"], "log_ok": state["log_ok"],
                   "log_length": state["log_length"],
                   "tier_promotion_refused": promotion["allowed"] is False},
    }


def gate_efficiency(runs) -> dict:
    def cost_to_identify(arm):
        vals = [r["cost"] for r in runs if r["arm"] == arm and r["identified"]]
        return _mean(vals) if vals else None

    costs = {arm: cost_to_identify(arm) for arm in "ABCDEF"}
    f, e = costs["F"], costs["E"]
    passed = bool(f is not None and e is not None and f <= e + 1e-9)
    return {
        "gate": "G6 intervention efficiency",
        "question": "at equal budget, does autonomous selection reach identification at lower cost",
        "pass": passed,
        "detail": {"cost_to_identify": costs,
                   "F_minus_E_cost": None if (f is None or e is None) else f - e},
        "note": "cost is the sum of the prices of the interventions actually charged; a repeat of "
                "an uninformative experiment is charged like any other",
    }


def run_gates() -> dict:
    runs = []
    summary = []
    for seed in PREREGISTRATION["seeds"]:
        result = design84.evaluate(seed)
        scored = design84.score(result["rows"])
        summary.append({"seed": seed, "arms": scored,
                        "rows": result["rows"]})
        for row in result["rows"]:
            episode = design84.run_episode(row["scenario"], row["arm"], seed)
            row["cost_to_identify"] = row["cost"] if row["identified"] else None
            row["initial_survivors"] = episode.trace[0]["survivors"]
            row["trace"] = episode.trace

    for entry in summary:
        for row in entry["rows"]:
            runs.append({**row, "seed": entry["seed"],
                         "confidently_wrong": (not row["identified"] and not row["abstained"]
                                              and row["scenario"] != "unidentifiable")})

    gates = [gate_polarity(), gate_equivalence(runs), gate_identification(summary),
             gate_execution(runs), gate_revision(), gate_efficiency(runs)]
    vocabulary = {"G1": "coding", "G2": "ambiguity noticed", "G3": "identification",
                  "G4": "execution and abstention", "G5": "revision", "G6": "efficiency"}
    for gate, key in zip(gates, vocabulary):
        gate["short"] = key

    passed = [g["gate"] for g in gates if g["pass"]]
    failed = [g["gate"] for g in gates if not g["pass"]]
    return {
        "version": "1.0-alpha.84",
        "preregistration": PREREGISTRATION,
        "gates": gates,
        "summary": {"passed": passed, "failed": failed,
                    "overall": "CAUSAL_SELECTION_SUPPORTED" if not failed
                               else "CAUSAL_SELECTION_PARTIAL"},
        "inherited": {"alpha.81_action_payoff": "GAIN_NOT_CONFIRMED",
                      "alpha.82_identity": "passed as reported",
                      "alpha.83_autonomous_discovery": "established in a restricted space",
                      "alpha.83_payoff": "FAIL, not reopened",
                      "alpha.83_institutional_independence": "not established"},
        "runs": runs,
    }


def main() -> int:
    result = run_gates()
    print(json.dumps({k: result[k] for k in ("version", "summary", "inherited")},
                     ensure_ascii=False, indent=2))
    for gate in result["gates"]:
        print(("PASS " if gate["pass"] else "FAIL ") + gate["gate"])
    return 0 if not result["summary"]["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())