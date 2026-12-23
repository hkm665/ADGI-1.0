"""alpha.85 gates: execution, open space, selection, budget, revision, and utility over a task family.

The pre-registration is frozen data. Its job is to make the next six numbers unfalsifiable in advance
and checkable afterwards -- including the ones that come out badly.
"""
from __future__ import annotations

import json
import math
import statistics

from . import audit85, budget85, engine85, openworld85, revision84

PREREGISTRATION = {
    "version": "1.0-alpha.85",
    "seeds": [101, 202, 303, 404, 505, 606, 707, 808],
    "tasks": list(engine85.TASKS),
    "arms": list("ABCDEF"),
    "primary_comparison": ["F", "E"],
    "secondary_comparisons": [["F", "D"], ["F", "C"], ["F", "A"]],
    "primary_metric": "decision_utility",
    "min_effect": 0.10,
    "alpha": 0.05,
    "multiplicity": "holm",
    "utility_weights": {"correct": 1.0, "wrong": -1.0, "abstain": 0.0, "cost": 0.15},
    "value_of_resolution": engine85.VALUE_OF_RESOLUTION,
    "cost_units": {"experiment": "scenario price", "retry": "scenario price",
                   "computation": budget85.COMPUTE_RATE, "revision": budget85.REVISION_RATE,
                   "verification": budget85.VERIFY_RATE},
    "stopping_rule": "continue iff max_a info_gain_fraction(a) * value_of_resolution > cost(a)",
    "execution_rule": "only an audit-certified execution may update a hypothesis set; no record "
                      "means no interventional evidence",
    "arm_definitions": {
        "A": "random feasible intervention",
        "B": "fixed cycle",
        "C": "maximum disagreement",
        "D": "maximum information gain, cost-blind",
        "E": "maximum information gain per unit cost, no stopping rule, no audit, no expansion",
        "F": "E + audit-based execution classification + expected-utility stopping + lone-candidate "
             "testing + incompleteness detection and space expansion + abstention",
    },
    "declared_limitations": [
        "all interventions are simulated; nothing here licenses a claim about a real system",
        "one latent family with one functional form: expansion is admitted, invention is not",
        "tasks and policy share an author: mechanism independence, not institutional independence",
        "utility weights were chosen by the author and are frozen, not derived",
    ],
}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _paired_ci(a, b):
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    mean = _mean(diffs)
    if n < 2:
        return {"mean": mean, "ci": [mean, mean], "p_value": 1.0}
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n) if sd else 0.0
    p = 1.0 if se == 0 else math.erfc(abs(mean / se) / math.sqrt(2))
    z = 1.959963985
    return {"mean": mean, "ci": [mean - z * se, mean + z * se], "p_value": p, "sd": sd}


def _holm(pvals):
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    out, previous, m = {}, 0.0, len(order)
    for i, (name, p) in enumerate(order):
        adjusted = min(1.0, max(previous, (m - i) * p))
        out[name] = adjusted
        previous = adjusted
    return out


def run_matrix() -> dict:
    episodes = []
    for seed in PREREGISTRATION["seeds"]:
        for task in PREREGISTRATION["tasks"]:
            for arm in PREREGISTRATION["arms"]:
                episodes.append(engine85.run_task(task, arm, seed))
    return {"episodes": episodes}


def gate_execution(runs) -> dict:
    """Does the system keep request, execution and evidence apart -- and does the old heuristic fail?"""
    states = {}
    for e in runs:
        for st in e["execution_states"]:
            states[st] = states.get(st, 0) + 1

    # The alpha.84 heuristic, replayed on real batches: "no shrinkage means it did not run".
    heuristic_wrong = 0
    checked = 0
    for task_name in ("silent_failure", "audit_absent"):
        task = engine85.TASKS[task_name]
        for seed in PREREGISTRATION["seeds"]:
            observation = engine85.observe(task, seed)
            candidates = engine85.survivors(observation)
            for variable in task.interventable:
                batch = engine85.run_do(task, variable, 1, seed + 3)
                shrank = set(engine85.survivors(batch["rows"], candidates)) != set(candidates)
                guess = audit85.statistical_guess(shrank)
                truth = audit85.classify(
                    audit85.ExecutionRecord("probe", variable, 1, batch["applied"], "probe"),
                    shrank)
                checked += 1
                if guess != truth:
                    heuristic_wrong += 1

    absent = [e for e in runs if e["task"] == "audit_absent" and e["arm"] == "F"]
    refused = all(audit85.EXECUTION_UNKNOWN in e["execution_states"] for e in absent)
    abstained = all(e["outcome"] == "abstain" for e in absent)
    passed = (len(states) >= 3 and heuristic_wrong > 0 and refused and abstained)
    return {"gate": "G1 execution identifiability",
            "question": "are requested, executed and evidential kept apart, with no record meaning "
                        "no conclusion",
            "pass": bool(passed),
            "detail": {"state_counts": states,
                       "alpha84_heuristic_errors": heuristic_wrong,
                       "alpha84_heuristic_probes": checked,
                       "heuristic_error_rate": round(heuristic_wrong / checked, 4) if checked else 0,
                       "unknown_never_updates": refused,
                       "audit_absent_abstains": abstained},
            "note": "the old heuristic is not wrong because it is crude; it is wrong because "
                    "non-shrinkage has two causes and one observation cannot separate them"}


def gate_open_space(runs) -> dict:
    conf = [e for e in runs if e["task"] == "confounded"]
    f_rows = [e for e in conf if e["arm"] == "F"]
    detected = sum(1 for e in f_rows if e["expansion"] is not None)
    accepted = sum(1 for e in f_rows if e["expansion"] and
                   e["expansion"]["verification"]["accepted"])
    correct = sum(1 for e in f_rows if e["outcome"] == "correct")
    others = [e for e in conf if e["arm"] != "F"]
    others_wrong = sum(1 for e in others if e["outcome"] == "wrong")
    advantage = [e["expansion"]["verification"]["advantage"] for e in f_rows
                 if e["expansion"] and e["expansion"]["verification"]["accepted"]]
    return {"gate": "G2 open hypothesis space",
            "question": "when the truth is outside the candidate set, is the space reported "
                        "incomplete rather than searched anyway",
            "pass": bool(detected == len(f_rows) and accepted == len(f_rows) and correct == len(f_rows)
                         and others_wrong == len(others)),
            "detail": {"F_episodes": len(f_rows), "incompleteness_detected": detected,
                       "expansion_verified": accepted, "F_correct": correct,
                       "control_episodes": len(others), "control_confidently_wrong": others_wrong,
                       "mean_latent_advantage": round(_mean(advantage), 4) if advantage else None,
                       "reported_state": (f_rows[0]["expansion"]["verdict"]["state"]
                                          if f_rows and f_rows[0]["expansion"] else None)},
            "note": "every control arm answers x1 with full confidence; x1 is the variable the "
                    "confounder drives, so the answer is wrong in a way no amount of data fixes"}


def gate_selection(runs) -> dict:
    decoy = [e for e in runs if e["task"] == "decoy"]
    eq = [e for e in runs if e["task"] == "equivalence"]
    f_decoy = sum(1 for e in decoy if e["arm"] == "F" and e["outcome"] == "correct")
    c_decoy = max(sum(1 for e in decoy if e["arm"] == a and e["outcome"] == "correct")
                  for a in "ABCDE")
    eq_ok = all(e["outcome"] == "correct" for e in eq if e["arm"] == "F")
    return {"gate": "G3 autonomous experiment selection",
            "question": "does the chosen experiment separate the rivals, including the confound",
            "pass": bool(eq_ok and f_decoy > c_decoy),
            "detail": {"equivalence_F_correct": eq_ok,
                       "decoy_F_correct": f_decoy,
                       "decoy_best_control": c_decoy,
                       "decoy_episodes_per_arm": len(decoy) // 6}}


def gate_budget(runs) -> dict:
    per_arm = {}
    for arm in "ABCDEF":
        eps = [e for e in runs if e["arm"] == arm]
        per_arm[arm] = budget85.summarise(eps)

    f = [e for e in runs if e["arm"] == "F"]
    settled = [e for e in f if e["task"] == "settled"]
    worthless = [e for e in f if e["task"] in ("unidentifiable", "expensive")]
    stop_fired = sum(1 for e in f if e["stopped_reason"] in ("not_worth_it", "resolved"))
    passed = (all(e["cost"]["total"] < 0.5 for e in settled)
              and all(e["cost"]["total"] < 0.5 for e in worthless)
              and per_arm["F"]["wrong"] == 0)
    return {"gate": "G4 cost accounting and stopping",
            "question": "is the budget spent on purpose, and reported over every task rather than "
                        "the successes",
            "pass": bool(passed),
            "detail": {"per_arm": per_arm,
                       "F_settled_mean_cost": round(_mean([e["cost"]["total"] for e in settled]), 4),
                       "F_worthless_task_mean_cost": round(_mean([e["cost"]["total"]
                                                                  for e in worthless]), 4),
                       "F_stop_rule_firings": stop_fired,
                       "F_budget_exhausted": per_arm["F"]["budget_exhausted"],
                       "F_wasted_budget_share": per_arm["F"]["wasted_budget_share"]},
            "note": "cost per correct is reported beside the success-only mean, because dividing by "
                    "successes is exactly how a cheap quitter looks efficient"}


def gate_revision(runs) -> dict:
    conf = [e for e in runs if e["task"] == "confounded" and e["arm"] == "F"]
    first = conf[0] if conf else None
    registry = revision84.ModelRegistry()
    registry.register("x1", "simulated", [(0, 0), (0, 1), (1, 0), (1, 1)],
                      {"observational_accuracy": 0.692})
    outcome = registry.revise(
        {"cell": ["do(x1)"], "observed": 0.521, "predicted": "y = x1"},
        "latent(U->x1, U->y)", [(0, 0), (0, 1), (1, 0), (1, 1)],
        {"scope": [(0, 0), (0, 1), (1, 0), (1, 1)], "holdout_loglik": 0.44})
    state = registry.snapshot()
    old = state["versions"][0]
    new = state["versions"][1]
    passed = (old["status"] == "downgraded" and new["status"] == "active"
              and state["log_ok"] and first is not None and first["expansion"]["verification"][
                  "accepted"])
    return {"gate": "G5 counterexample-driven revision",
            "question": "does a refuted space get replaced by an audited expansion with history",
            "pass": bool(passed),
            "detail": {"old_status": old["status"], "old_reason": old["reason"],
                       "new_structure": new["structure"], "log_length": state["log_length"],
                       "log_ok": state["log_ok"],
                       "expansion_trail": (first["expansion"]["verdict"]["state"]
                                           if first and first["expansion"] else None),
                       "verification": (first["expansion"]["verification"]
                                        if first and first["expansion"] else None)},
            "note": "the expansion is admitted on a fresh batch the fitter never saw, and the old "
                    "model stays in the record with its reason attached"}


def cost_weight_sensitivity(runs) -> dict:
    """The utility weights were chosen by the author, so the finding has to survive other choices.

    Only the cost weight is swept: rewarding a correct answer and punishing a confident wrong one
    is the part of the score that is not arbitrary.
    """
    out = {}
    for weight in (0.0, 0.075, 0.15, 0.30, 0.50, 0.75):
        weights = {"correct": 1.0, "wrong": -1.0, "abstain": 0.0, "cost": weight}
        per_arm = {a: budget85.summarise([e for e in runs if e["arm"] == a], weights)[
            "decision_utility"] for a in "ABCDEF"}
        out[str(weight)] = {"per_arm": per_arm,
                            "F_minus_E": round(per_arm["F"] - per_arm["E"], 4),
                            "F_positive": per_arm["F"] > 0}
    robust = all(v["F_minus_E"] > 0 for v in out.values())
    return {"robust": bool(robust), "F_always_ahead": robust, "sweep": out,
            "note": "a finding that only holds at the author's favourite weight is not a finding"}


def gate_utility(summary, prereg=PREREGISTRATION) -> dict:
    per_seed = {arm: [s[arm]["decision_utility"] for s in summary] for arm in "ABCDEF"}
    diff = _paired_ci(per_seed["E"], per_seed["F"])
    pvals = {"FvE": diff["p_value"]}
    for left, right in prereg["secondary_comparisons"]:
        pvals[f"{left}v{right}"] = _paired_ci(per_seed[right], per_seed[left])["p_value"]
    adjusted = _holm(pvals)
    passed = diff["mean"] >= prereg["min_effect"] and diff["ci"][0] > 0
    return {"gate": "G6 overall decision utility",
            "question": "at equal budget and equal task distribution, is autonomous epistemic "
                        "control worth more than the fixed rule",
            "pass": bool(passed),
            "detail": {"mean_utility": {a: round(_mean(per_seed[a]), 4) for a in "ABCDEF"},
                       "F_minus_E": round(diff["mean"], 4), "ci95": [round(diff["ci"][0], 4),
                                                                     round(diff["ci"][1], 4)],
                       "min_effect": prereg["min_effect"], "per_seed_F": per_seed["F"],
                       "holm_adjusted_p": adjusted},
            "note": "utility counts a wrong confident answer as worse than silence, and charges "
                    "0.15 per budget unit; abstention is neither rewarded nor punished"}


def run_gates() -> dict:
    matrix = run_matrix()
    runs = matrix["episodes"]
    summary = []
    for seed in PREREGISTRATION["seeds"]:
        subset = [e for e in runs if e["seed"] == seed]
        summary.append({arm: budget85.summarise([e for e in subset if e["arm"] == arm])
                        for arm in "ABCDEF"})
    gates = [gate_execution(runs), gate_open_space(runs), gate_selection(runs),
             gate_budget(runs), gate_revision(runs), gate_utility(summary)]
    robustness = cost_weight_sensitivity(runs)
    failed = [g["gate"] for g in gates if not g["pass"]]
    return {"version": "1.0-alpha.85", "preregistration": PREREGISTRATION, "gates": gates,
            "summary": {"passed": [g["gate"] for g in gates if g["pass"]], "failed": failed,
                        "overall": "EPISTEMIC_CONTROL_SUPPORTED" if not failed
                                   else "EPISTEMIC_CONTROL_PARTIAL"},
            "per_seed": summary, "robustness": robustness, "runs": runs,
            "inherited": {"alpha.81_action_payoff": "GAIN_NOT_CONFIRMED",
                          "alpha.83_payoff": "FAIL, not reopened",
                          "alpha.83_institutional_independence": "not established",
                          "alpha.84_efficiency": "FAIL, not reopened",
                          "alpha.84_polarity": {"coding_bug_fixed": True,
                                                "polarity_identifiable": False}}}


def main() -> int:
    result = run_gates()
    print(json.dumps({"version": result["version"], "summary": result["summary"],
                      "inherited": result["inherited"],
                      "robustness": result["robustness"]["sweep"] if result.get("robustness")
                      else None}, ensure_ascii=False, indent=2))
    for gate in result["gates"]:
        print(("PASS " if gate["pass"] else "FAIL ") + gate["gate"])
    return 0 if not result["summary"]["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())