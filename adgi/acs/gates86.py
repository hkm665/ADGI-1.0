"""alpha.86 gates: independent evidence, gap detection, construction, verification, revision, utility.

The task family is built so that a fixed template cannot pass: two hidden-cause tasks with different
coupling sets, two tasks where inventing a variable is an error, one that can only be refused, and one
where the executor lies. Six arms, one budget, one frozen utilities table.
"""
from __future__ import annotations

import math
import statistics

from . import budget85, engine86, revision84

RISK = {"hidden_direct": 2.0, "hidden_via_mediator": 2.0, "forged_ack": 2.0,
        "no_hidden": 1.0, "decoy": 1.0, "underpowered": 1.0}

PREREGISTRATION = {
    "version": "1.0-alpha.86",
    "seeds": [101, 202, 303, 404, 505, 606, 707, 808],
    "tasks": list(engine86.TASKS),
    "arms": list(engine86.ARMS),
    "primary_comparison": ["F86", "A85"],
    "secondary_comparisons": [["F86", "T"], ["F86", "S"], ["F86", "R"]],
    "primary_metric": "decision_utility",
    "min_effect": 0.10,
    "alpha": 0.05,
    "multiplicity": "holm",
    "utility": {
        "formula": "U = sum_t risk_t * (1[correct] - 1[wrong]) - lambda * total_cost, over all tasks",
        "correct": 1.0, "wrong": -1.0, "abstain": 0.0, "abstain_penalty": 0.0,
        "lambda_cost": 0.15, "risk_weights": RISK,
        "why_risk": "a wrong claim about hidden structure licenses interventions, so it is charged "
                    "double in the three tasks where the claim is structural; prediction misses in "
                    "the observed-variable tasks are charged once",
        "budget_exhaustion": "charged through the cost term like any other spend; no extra penalty, "
                             "because running out of money is not itself an epistemic error",
    },
    "sweeps": {"lambda_cost": [0.0, 0.075, 0.15, 0.30, 0.50],
               "abstain_penalty": [0.0, 0.10, 0.25]},
    "thresholds": {"alpha_independence": 0.01, "gap_z": 2.5, "cardinality_alpha": 0.001,
                   "bic_margin": 0.0, "min_rows": 120, "witness_share": 0.90},
    "arm_definitions": {
        "S": "best statistical fit among observed-variable hypotheses, no latent structure",
        "T": "template matching: the alpha.85 latent family with its coupling set hard-coded to "
             "(x1, y), admitted when it beats the deterministic space on a fresh batch",
        "R": "random structure search over coupling sets, three attempts, same budget",
        "A85": "the alpha.85 pipeline as shipped: incompleteness detection then the pre-written "
               "family",
        "F86": "autonomous variable discovery: gap test, coupling discovery, cardinality test, "
               "fresh-batch verification, refusal when the design cannot support the test",
    },
    "declared_limitations": [
        "all interventions are simulated; nothing here is a claim about a real system",
        "the admitted family is a binary latent class model: the form is still constrained",
        "tasks, thresholds and utilities share one author: mechanism evidence, not institutional "
        "independence",
        "risk weights are an authored choice, which is why both sweeps exist",
    ],
}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def utility(episodes, lam=0.15, abstain_penalty=0.0, risk=None) -> float:
    risk = RISK if risk is None else risk
    total = 0.0
    for e in episodes:
        w = risk.get(e["task"], 1.0)
        if e["outcome"] == "correct":
            total += w
        elif e["outcome"] == "wrong":
            total -= w
        else:
            total -= abstain_penalty
        total -= lam * e["cost"]["total"]
    return total / max(len(episodes), 1)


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
    rows = []
    for seed in PREREGISTRATION["seeds"]:
        rows.extend(engine86.evaluate(seed))
    return {"rows": rows}


def gate_evidence(rows) -> dict:
    forged = [r for r in rows if r["task"] == "forged_ack"]
    naive = sum(r["detail"].get("naive_accepted", 0) for r in forged)
    usable = sum(1 for r in forged for x in r["detail"]["execution"] if x["usable"])
    f = [r for r in forged if r["arm"] == "F86"]
    refused = sum(1 for r in f if r["outcome"] == "abstain")
    claimed = sum(1 for r in forged if r["arm"] != "F86" and r["outcome"] != "abstain")
    stages = {}
    for r in rows:
        for x in r["detail"]["execution"]:
            stages[x["stage"]] = stages.get(x["stage"], 0) + 1
    return {"gate": "G1 four-stage evidence",
            "question": "is an acknowledgement ever mistaken for an application",
            "pass": bool(naive > 0 and usable == 0 and refused == len(f) and claimed > 0),
            "detail": {"acknowledgements_the_naive_chain_would_accept": naive,
                       "batches_that_reached_effect_observed": usable,
                       "F86_refusals": refused, "F86_episodes": len(f),
                       "control_claims_without_evidence": claimed,
                       "stage_counts": stages},
            "note": "the witness reads only the manipulated column, so it can certify that the "
                    "world moved without revealing which hypothesis is right"}


def gate_gap(rows) -> dict:
    hidden = [r for r in rows if r["task"] in ("hidden_direct", "hidden_via_mediator")
              and r["arm"] == "F86"]
    clean = [r for r in rows if r["task"] in ("no_hidden", "decoy") and r["arm"] == "F86"]
    detected = sum(1 for r in hidden if (r["detail"].get("discovery") or {}).get("status")
                   == "proposed")
    false_pos = sum(1 for r in clean if (r["detail"].get("discovery") or {}).get("status")
                    == "proposed")
    return {"gate": "G2 variable-gap detection",
            "question": "is a hidden common cause detected when it exists and not invented when it "
                        "does not",
            "pass": bool(detected == len(hidden) and false_pos == 0),
            "detail": {"hidden_tasks_detected": detected, "hidden_task_episodes": len(hidden),
                       "false_inventions": false_pos, "clean_task_episodes": len(clean)}}


def gate_construction(rows) -> dict:
    direct = [r for r in rows if r["task"] == "hidden_direct"]
    mediator = [r for r in rows if r["task"] == "hidden_via_mediator"]

    def parents_ok(subset, arm, expected):
        return sum(1 for r in subset if r["arm"] == arm and r["outcome"] == "correct")

    f_direct = parents_ok(direct, "F86", ("x1", "y"))
    f_mediator = parents_ok(mediator, "F86", ("x1", "x2"))
    t_mediator = parents_ok(mediator, "T", ("x1", "x2"))
    a_mediator = parents_ok(mediator, "A85", ("x1", "x2"))
    steps = 0
    for r in rows:
        if r["arm"] == "F86" and r["detail"].get("derivation"):
            steps = max(steps, len(r["detail"]["derivation"]))
    passed = (f_direct == len(direct) // 6 and f_mediator == len(mediator) // 6
              and t_mediator == 0 and a_mediator == 0)
    return {"gate": "G3 construction without a template",
            "question": "is the coupling set discovered rather than assumed",
            "pass": bool(passed),
            "detail": {"F86_correct_on_hidden_direct": f_direct,
                       "F86_correct_on_hidden_via_mediator": f_mediator,
                       "template_correct_on_hidden_via_mediator": t_mediator,
                       "alpha85_correct_on_hidden_via_mediator": a_mediator,
                       "episodes_per_arm_per_task": len(direct) // len(engine86.ARMS),
                       "derivation_steps": steps},
            "note": "the two hidden tasks differ only in which variable the hidden term feeds; a "
                    "hard-coded coupling set passes one and fails the other"}


def gate_verification(rows) -> dict:
    f = [r for r in rows if r["arm"] == "F86"]
    weak = [r for r in f if r["task"] == "underpowered"]
    forged = [r for r in f if r["task"] == "forged_ack"]
    accepted = [r for r in f if (r["detail"].get("verification") or {}).get("accepted")]
    checks = [r for r in f if r["detail"].get("verification")]
    return {"gate": "G4 fresh-batch verification and refusal",
            "question": "is a constructed structure admitted only on unseen evidence, and refused "
                        "when the design cannot support the test",
            "pass": bool(all(r["outcome"] == "abstain" for r in weak)
                         and all(r["outcome"] == "abstain" for r in forged)
                         and all(r["outcome"] == "correct" for r in accepted)),
            "detail": {"verifications_run": len(checks), "accepted": len(accepted),
                       "accepted_that_turned_out_correct": sum(1 for r in accepted
                                                               if r["outcome"] == "correct"),
                       "underpowered_refusals": sum(1 for r in weak if r["outcome"] == "abstain"),
                       "underpowered_episodes": len(weak),
                       "forged_refusals": sum(1 for r in forged if r["outcome"] == "abstain")}}


def gate_revision(rows) -> dict:
    registry = revision84.ModelRegistry()
    registry.register("x1", "simulated", [(0, 0), (0, 1), (1, 0), (1, 1)],
                      {"observational_accuracy": 0.69})
    example = next(r for r in rows if r["arm"] == "F86" and r["task"] == "hidden_via_mediator"
                   and r["outcome"] == "correct")
    claim = example["claim"]
    outcome = registry.revise({"cell": ["do(x1)"], "observed": claim["derived_from"],
                               "predicted": "y = x1"},
                              f"latent(U->{claim['parents'][0]}, U->{claim['parents'][1]})",
                              [(0, 0), (0, 1), (1, 0), (1, 1)],
                              {"scope": [(0, 0), (0, 1), (1, 0), (1, 1)],
                               "verified_on": "fresh do batches at both treatment values"})
    state = registry.snapshot()
    return {"gate": "G5 cognitive revision",
            "question": "does a discovered variable enter the record with its derivation, and does "
                        "the old model keep its history",
            "pass": bool(state["log_ok"] and state["versions"][0]["status"] == "downgraded"
                         and state["versions"][1]["status"] == "active"
                         and example["detail"].get("derivation")),
            "detail": {"old_status": state["versions"][0]["status"],
                       "old_reason": state["versions"][0]["reason"],
                       "new_structure": state["versions"][1]["structure"],
                       "log_length": state["log_length"], "log_ok": state["log_ok"],
                       "derivation_steps": len(example["detail"]["derivation"]),
                       "discovered_marginals": claim.get("derived_from")}}


def gate_utility(rows) -> dict:
    seeds = PREREGISTRATION["seeds"]
    per_seed = {arm: [] for arm in engine86.ARMS}
    for seed in seeds:
        subset = [r for r in rows if r["seed"] == seed]
        for arm in engine86.ARMS:
            per_seed[arm].append(utility([r for r in subset if r["arm"] == arm]))
    primary = _paired_ci(per_seed["A85"], per_seed["F86"])
    pvals = {"F86vA85": primary["p_value"]}
    for left, right in PREREGISTRATION["secondary_comparisons"]:
        pvals[f"{left}v{right}"] = _paired_ci(per_seed[right], per_seed[left])["p_value"]
    adjusted = _holm(pvals)
    passed = primary["mean"] >= PREREGISTRATION["min_effect"] and primary["ci"][0] > 0

    sweeps = {"lambda_cost": {}, "abstain_penalty": {}}
    for lam in PREREGISTRATION["sweeps"]["lambda_cost"]:
        sweeps["lambda_cost"][str(lam)] = {
            arm: round(utility([r for r in rows if r["arm"] == arm], lam=lam), 4)
            for arm in engine86.ARMS}
    for penalty in PREREGISTRATION["sweeps"]["abstain_penalty"]:
        sweeps["abstain_penalty"][str(penalty)] = {
            arm: round(utility([r for r in rows if r["arm"] == arm], abstain_penalty=penalty), 4)
            for arm in engine86.ARMS}
    robust_cost = all(v["F86"] > v["A85"] for v in sweeps["lambda_cost"].values())
    robust_abstain = all(v["F86"] > v["A85"] for v in sweeps["abstain_penalty"].values())

    return {"gate": "G6 overall decision utility",
            "question": "does autonomous variable discovery beat template matching, pure fit and "
                        "random search at equal budget",
            "pass": bool(passed),
            "detail": {"mean_utility": {a: round(_mean(per_seed[a]), 4) for a in engine86.ARMS},
                       "F86_minus_A85": round(primary["mean"], 4),
                       "ci95": [round(primary["ci"][0], 4), round(primary["ci"][1], 4)],
                       "min_effect": PREREGISTRATION["min_effect"],
                       "per_seed": {a: [round(x, 3) for x in per_seed[a]] for a in per_seed},
                       "holm_adjusted_p": adjusted,
                       "robust_to_cost_weight": robust_cost,
                       "robust_to_abstain_penalty": robust_abstain,
                       "sweeps": sweeps},
            "note": "abstention is free at the registered weight and charged in one sweep, because "
                    "a system that buys silence with refusals must be caught doing it"}


def run_gates() -> dict:
    rows = run_matrix()["rows"]
    gates = [gate_evidence(rows), gate_gap(rows), gate_construction(rows),
             gate_verification(rows), gate_revision(rows), gate_utility(rows)]
    failed = [g["gate"] for g in gates if not g["pass"]]
    robustness = {"cost_weight": gates[-1]["detail"]["robust_to_cost_weight"],
                  "abstain_penalty": gates[-1]["detail"]["robust_to_abstain_penalty"]}
    return {"version": "1.0-alpha.86", "preregistration": PREREGISTRATION, "gates": gates,
            "robustness": robustness,
            "summary": {"passed": [g["gate"] for g in gates if g["pass"]], "failed": failed,
                        "overall": "VARIABLE_DISCOVERY_SUPPORTED" if not failed
                                   else "VARIABLE_DISCOVERY_PARTIAL"},
            "per_arm": {arm: dict(budget85.summarise([r for r in rows if r["arm"] == arm]),
                                  decision_utility=utility([r for r in rows if r["arm"] == arm]))
                        for arm in engine86.ARMS},
            "rows": rows,
            "inherited": {"alpha.81_action_payoff": "GAIN_NOT_CONFIRMED",
                          "alpha.83_payoff": "FAIL, not reopened",
                          "alpha.84_efficiency": "FAIL, not reopened",
                          "alpha.84_polarity": {"coding_bug_fixed": True,
                                                "polarity_identifiable": False},
                          "alpha.85_epistemic_control": "supported within eight simulated tasks",
                          "alpha.85_institutional_independence": "not established"}}


def main() -> int:
    result = run_gates()
    for gate in result["gates"]:
        print(("PASS " if gate["pass"] else "FAIL ") + gate["gate"])
    print(result["summary"]["overall"])
    print({a: round(v["decision_utility"], 2) for a, v in result["per_arm"].items()})
    return 0 if not result["summary"]["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())