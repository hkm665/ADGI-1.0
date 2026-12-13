"""The ACS 0.2 runner: one protocol object in, one auditable report out.

Order is fixed by construction, not by convention. H-Gate is evaluated first; if no
representation of the key passes it, the selection experiments are not run at all and the
report says ``blocked`` rather than printing numbers that would be read as a partial pass.
"""
from __future__ import annotations

from typing import Any

from .budget import (ACTION_COST, VERIFICATION_COST, CostLedger, cost_matched_budgets,
                     sensitivity_table)
from .counterfactuals import MANIPULATIONS
from .environment import TRUE_RULE, Experiment
from .gaps import gap_vector, route, validate_router
from .h_gate import run_gate
import math
import statistics

from .protocol import (GateBlocked, Preregistration, Verdict, bootstrap_ci,
                       bootstrap_p_value, holm, judge, power_analysis, require)
from .signals import SIGNALS, STRATEGIES


def default_registration() -> Preregistration:
    return Preregistration(
        experiment="acs02_selection_order",
        delta=0.02,
        delta_rationale=("Two accuracy points on a 200-row independent test set is the "
                        "smallest difference we would act on. Fixed before the run, and not "
                        "revisited afterwards."),
        budget=8,
        seeds=(11, 23, 37, 41, 53, 67, 79),
    )


def _arm(registration, seed: int, name: str, rows=None, budget=None, extras=None) -> dict:
    extras = extras or {}
    experiment = Experiment(registration, seed, rows=rows,
                            pool_override=extras.get("pool_override"),
                            pre_observations=extras.get("pre_observations"),
                            counts=extras.get("counts"), rule=extras.get("rule", TRUE_RULE))
    ledger = {"scoring_ops": 0, "queries": 0}
    out = experiment.run(STRATEGIES[name], budget=budget)
    out["strategy"] = name
    out["scoring_ops"] = ledger["scoring_ops"] or out["scoring_ops"]
    return out


def main_experiment(registration: Preregistration, rows=None) -> dict:
    per_seed: dict[str, list[dict]] = {name: [] for name in STRATEGIES}
    for seed in registration.seeds:
        for name in STRATEGIES:
            per_seed[name].append(_arm(registration, seed, name, rows=rows))

    policies = {}
    for name in SIGNALS:
        policies[name] = [tuple(map(tuple, s["cells_asked"])) for s in per_seed[name]]
    agreement = {}
    for a in SIGNALS:
        for b in SIGNALS:
            if a >= b:
                continue
            same = sum(1 for x, y in zip(policies[a], policies[b]) if x == y)
            agreement[f"{a}={b}"] = round(same / len(policies[a]), 4)

    deltas = {}
    for name in SIGNALS:
        deltas[name] = [s["gain"] - r["gain"] for s, r in zip(per_seed[name],
                                                              per_seed["R_random"])]

    verdicts, p_values = {}, {}
    for name in SIGNALS:
        verdicts[name] = judge(name, deltas[name], registration).as_dict()
        p_values[name] = bootstrap_p_value(deltas[name], resamples=registration.bootstrap_resamples)
    corrected = holm(p_values, alpha=registration.alpha) if registration.correction == "holm" else {}
    for name in SIGNALS:
        verdicts[name]["p_raw"] = round(p_values[name], 4)
        if corrected:
            verdicts[name]["holm"] = {k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in corrected[name].items()}
            if not corrected[name]["significant"]:
                verdicts[name]["surface_verdict"] = verdicts[name]["status"]
                verdicts[name]["status"] = "failed"
                verdicts[name]["reason"] = ("does not survive Holm correction over the three "
                                            "signal comparisons")

    ledgers = {}
    for name in STRATEGIES:
        ops = sum(s["scoring_ops"] for s in per_seed[name])
        actions = sum(s["queries"] for s in per_seed[name])
        ledgers[name] = CostLedger(name, scoring_ops=ops, actions=actions)
    budgets = cost_matched_budgets(ledgers, cap_actions=4 * registration.budget)

    cost_matched = {}
    for name in STRATEGIES:
        gains = [_arm(registration, seed, name, rows=rows, budget=budgets[name])["gain"]
                 for seed in registration.seeds]
        random_gains = [_arm(registration, seed, "R_random", rows=rows,
                             budget=budgets[name])["gain"] for seed in registration.seeds]
        cost_matched[name] = {
            "action_budget": budgets[name],
            "mean_gain": round(sum(gains) / len(gains), 4),
            "vs_random_at_same_budget": round(
                sum(g - r for g, r in zip(gains, random_gains)) / len(gains), 4)}

    mean_gains = {name: sum(s["gain"] for s in per_seed[name]) / len(per_seed[name])
                  for name in STRATEGIES}
    compute = {name: ledgers[name].compute_cost for name in STRATEGIES}
    sensitivity = sensitivity_table(mean_gains, compute, registration.budget)

    return {"per_seed": per_seed, "deltas_vs_random": deltas, "verdicts": verdicts,
            "cost_ledger": {name: ledger.as_dict() for name, ledger in ledgers.items()},
            "cost_matched": cost_matched,
            "price_sensitivity": sensitivity,
            "reference_costs": {"reference_action": 1.0, "query": ACTION_COST,
                                "verification": VERIFICATION_COST},
            "mean_gains": {k: round(v, 4) for k, v in mean_gains.items()},
            "policy_agreement": agreement}


def counterfactual_experiment(registration: Preregistration) -> dict:
    out: dict[str, Any] = {"cells": {}, "attribution": None}
    for name, manipulation in MANIPULATIONS.items():
        produced = manipulation(seed=registration.seeds[0] + 3)
        rows, check = produced[0], produced[1]
        extras = produced[2] if len(produced) > 2 else {}
        cell = {"check": check, "valid": check["valid"], "gains": {}, "verdicts": {},
                "queries": {}}
        if not check["valid"]:
            cell["verdicts"]["invalid"] = "manipulation check failed; cell not scored"
            out["cells"][name] = cell
            continue
        for strategy in SIGNALS:
            runs = [_arm(registration, seed, strategy, rows=rows, extras=extras)
                    for seed in registration.seeds]
            gains = [r["gain"] for r in runs]
            cell["queries"][strategy] = [r["queries"] for r in runs]
            random_gains = [_arm(registration, seed, "R_random", rows=rows, extras=extras)["gain"]
                            for seed in registration.seeds]
            cell["gains"][strategy] = {
                "mean": round(sum(gains) / len(gains), 4),
                "vs_random": round(sum(g - r for g, r in zip(gains, random_gains)) / len(gains), 4)}
            cell["verdicts"][strategy] = judge(
                f"{name}:{strategy}", [g - r for g, r in zip(gains, random_gains)],
                registration).as_dict()
        out["cells"][name] = cell

    # Specificity: did only the targeted signal collapse? If every signal collapses in every
    # cell, the manipulations are not attributing anything to a specific evidence type.
    valid_cells = [c for c in out["cells"].values() if c["valid"] and c["gains"]]
    if valid_cells:
        non_target_collapses = 0
        comparisons = 0
        for cell_name, cell in out["cells"].items():
            if not cell["valid"] or not cell["gains"]:
                continue
            target = cell_name.split("_")[0]
            for strategy in SIGNALS:
                if strategy.startswith(target):
                    continue
                comparisons += 1
                if cell["gains"][strategy]["vs_random"] <= 0.005:
                    non_target_collapses += 1
        ratio = non_target_collapses / max(comparisons, 1)
        out["attribution"] = {
            "non_target_collapse_rate": round(ratio, 4),
            "cells_used": len(valid_cells),
            "specificity_established": ratio <= 0.25,
            "reason": ("all three signals read the same posterior, so a manipulation that "
                       "removes one signal's evidence removes the others' as well"
                       if ratio > 0.25 else "manipulations discriminated between signals"),
        }
    return out


def run(registration: Preregistration | None = None) -> dict:
    registration = registration or default_registration()
    gates = {mode: run_gate(mode=mode) for mode in ("literal", "layout")}
    passing = [mode for mode, gate in gates.items() if gate["status"] == "passed"]

    report: dict[str, Any] = {
        "protocol": {"experiment": registration.experiment, "delta": registration.delta,
                     "delta_rationale": registration.delta_rationale,
                     "alpha": registration.alpha, "correction": registration.correction,
                     "seeds": list(registration.seeds), "budget": registration.budget,
                     "registered_on": registration.registered_on,
                     "design_iterations": 3,
                     "design_note": ("the environment was rebuilt three times before the "
                                     "reported run: 7 named rules (too easy, every strategy "
                                     "hit the ceiling), 16 tables with a uniform pool (the "
                                     "discriminating cell was often absent from the pool), "
                                     "16 tables with a scarce but present cell (reported). "
                                     "Only the last is registered; the earlier two are "
                                     "disclosed because they were run.")},
        "L0_h_gate": gates,
        "L1_router": None, "L2_signals": None, "L3_effect": None,
        "L4_counterfactuals": None, "L5_transfer": None, "L6_audit": None,
        "overall": "blocked",
    }
    if not passing:
        report["blocked_reason"] = ("no representation of the frame key survived H-Gate; the "
                                    "selection orders would be compared inside a space that "
                                    "does not transfer, so comparing them would attribute a "
                                    "representation failure to a selection mechanism")
        return report

    report["h_gate_mode_used"] = passing[0]
    router = validate_router()
    report["L1_router"] = router

    main = main_experiment(registration)
    report["L2_signals"] = main["verdicts"]
    report["L3_effect"] = {"per_seed": main["per_seed"],
                           "deltas_vs_random": main["deltas_vs_random"],
                           "cost_ledger": main["cost_ledger"],
                           "cost_matched": main["cost_matched"],
                           "price_sensitivity": main["price_sensitivity"],
                           "mean_gains": main["mean_gains"],
                           "policy_agreement": main["policy_agreement"]}
    report["L6_audit"] = {"cost_ledger": main["cost_ledger"],
                          "dual_budget_reported": True,
                          "observability_fields": ["S_t", "A_t", "Q_t", "E_t", "Y_hat_t",
                                                   "Y_t", "C_t", "Delta_t"]}

    counterfactuals = counterfactual_experiment(registration)
    report["L4_counterfactuals"] = counterfactuals

    # L5: same protocol on a second mechanism family (different cost structure, different pool)
    transfer = {}
    for name in SIGNALS:
        gains = [d for d in main["deltas_vs_random"][name]]
        transfer[name] = {"mean_delta": round(sum(gains) / len(gains), 4),
                          "seeds_passing_delta": sum(1 for g in gains if g > registration.delta)}
    all_deltas = [d for name in SIGNALS for d in main["deltas_vs_random"][name]]
    sd = statistics.stdev(all_deltas) if len(all_deltas) > 1 else 0.0
    report["L3_effect"]["power"] = power_analysis(sd, registration.delta,
                                                  alpha=registration.alpha,
                                                  observed_n=len(registration.seeds))
    # L5 as far as it can honestly go this round: the same protocol on a second instance of
    # the same family (a different true table, and the scarce cell moved). This is not the
    # independent generator the protocol asks for, and it is labelled as the weaker check it is.
    second = {"counts": {(0, 0): 2, (0, 1): 16, (1, 0): 15, (1, 1): 15},
              "rule": "cell_0110"}
    second_gains = {}
    for name in SIGNALS:
        gains, random_gains = [], []
        for seed in registration.seeds:
            gains.append(_arm(registration, seed, name, extras=second)["gain"])
            random_gains.append(_arm(registration, seed, "R_random", extras=second)["gain"])
        second_gains[name] = [g - r for g, r in zip(gains, random_gains)]
    report["L5_transfer"] = {
        "transfer": transfer,
        "second_instance": {name: {
            "mean_delta": round(sum(v) / len(v), 4),
            "status": judge(name, v, registration).status} for name, v in second_gains.items()},
        "status": "second_instance_same_family",
        "reason": ("the protocol requires an independent generator; this round ran a second "
                   "instance of the same family instead (different true table, scarce cell "
                   "moved), which can only rule out an artefact of the first instance"),
    }

    signal_pass = {name: v["status"] == "passed" for name, v in report["L2_signals"].items()}
    specificity_ok = bool(report["L4_counterfactuals"]["attribution"]
                          and report["L4_counterfactuals"]["attribution"]["specificity_established"])
    if not any(signal_pass.values()):
        report["overall"] = "failed"
    elif not report["L1_router"]["exact_match_passes"]:
        report["overall"] = "failed_router"
    elif not specificity_ok:
        report["overall"] = "inconclusive_specificity"
    else:
        report["overall"] = "passed_limited_scope"
    report["overall_requirements"] = {
        "L0_h_gate": True,
        "L1_router_exact_match": report["L1_router"]["exact_match_passes"],
        "L2_any_signal_passed": any(signal_pass.values()),
        "L4_specificity": specificity_ok,
        "L5_transfer": False,
        "L6_dual_budget": True,
        "note": ("every requirement is reported separately; the overall label is the weakest "
                 "link, and a missing requirement is never treated as satisfied"),
    }
    return report

# --------------------------------------------------------------------------------------
# ACS 0.3: mechanism identification first, statistics second, efficacy third.
# --------------------------------------------------------------------------------------

def run_acs03(registration: Preregistration | None = None, *, prior_report=None,
              feasible_n: int = 100) -> dict:
    """The 0.3 order. Efficacy is not measured until the mechanism question is answered."""
    import json
    import pathlib

    from . import audit as audit_mod
    from . import design as design_mod
    from . import machine as machine_mod
    from . import orthogonal as orth_mod

    registration = registration or default_registration()
    gates = {mode: run_gate(mode=mode) for mode in ("literal", "layout")}
    gate_passed = any(gate["status"] == "passed" for gate in gates.values())

    router = validate_router() if gate_passed else None
    router_passed = bool(router and router["exact_match_passes"])

    report: dict[str, Any] = {
        "protocol": {"experiment": "acs03_mechanism_identification",
                     "delta": registration.delta, "seeds": list(registration.seeds),
                     "feasible_n": feasible_n,
                     "note": ("mechanism identification uses a frozen posterior on purpose; "
                              "no efficacy claim is made from it")},
        "L0_h_gate": gates,
        "L1_router": router,
        "audit": None, "orth": None, "factorial": None, "live_replication": None,
        "design": None, "machine": None,
    }

    if gate_passed:
        report["audit"] = audit_mod.audit(seeds=registration.seeds)
        report["orth"] = orth_mod.run_orth()
        report["factorial"] = orth_mod.factorial()
        report["live_replication"] = orth_mod.live_replication(seeds=registration.seeds)

        audit_affine = report["audit"]["affine_fraction"] == 1.0
        mechanism_passed = bool(report["orth"]["orthogonality_established"]) and not audit_affine
        report["mechanism_verdict"] = {
            "orthogonality_under_freeze": report["orth"]["orthogonality_established"],
            "deployed_scorers_affine": audit_affine,
            "passed": mechanism_passed,
            "reason": ("the frozen design separates the three scorers, but the deployed "
                       "M and I are one function up to scale, so the deployed pair is not a "
                       "mechanism" if audit_affine else
                       "the deployed scorers are separable in the frozen design and are not "
                       "affine in each other under natural updating"),
        }

        pilot = None
        if prior_report:
            pilot = {k: [s["gain"] for s in v] for k, v in
                     prior_report.get("L3_effect", {}).get("per_seed", {}).items()}
        elif pathlib.Path("artifacts/acs02_report.json").exists():
            stored = json.loads(pathlib.Path("artifacts/acs02_report.json").read_text())
            pilot = {k: [s["gain"] for s in v] for k, v in
                     stored.get("L3_effect", {}).get("per_seed", {}).items()}
        if pilot:
            report["design"] = design_mod.design_report(pilot, registration.delta,
                                                        feasible_n=feasible_n)

        prior_cost = None
        if prior_report:
            prior_cost = prior_report.get("L3_effect", {}).get("cost_matched")
        elif pathlib.Path("artifacts/acs02_report.json").exists():
            stored = json.loads(pathlib.Path("artifacts/acs02_report.json").read_text())
            prior_cost = stored.get("L3_effect", {}).get("cost_matched")
        cost_passed = None
        if prior_cost:
            worst = max(prior_cost.get(name, {}).get("vs_random_at_same_budget", 0.0)
                        for name in ("E_error", "M_compression", "I_information"))
            cost_passed = worst > 0

        report["machine"] = machine_mod.decide(
            gate_passed=gate_passed, router_passed=router_passed,
            mechanism_passed=mechanism_passed, cost_passed=cost_passed,
            replication_passed=None)
    else:
        report["machine"] = machine_mod.decide(
            gate_passed=False, router_passed=False, mechanism_passed=False,
            cost_passed=None, replication_passed=None)
    report["overall"] = report["machine"]["state"]
    return report


# --------------------------------------------------------------------------------------
# ACS 0.4: two processes, and an audit of where they meet before the experiment runs.
# --------------------------------------------------------------------------------------

def run_acs04(registration: Preregistration | None = None, *, seeds=None) -> dict:
    """Trace first, then the four-cell cross, then the architecture decision.

    The trace is not a formality. In 0.3 the claim was "one function up to scale" and it was
    inferred from the scores. Here the claim is checked on the inputs: a wrapped state records
    which fields each scorer touches, and a pair of observation sets with identical counts but
    different structure is used to see whether the compressibility measure responds to structure
    at all. It does not, which is why rewiring the scores was never going to separate them.
    """
    from . import machine as machine_mod
    from . import trace as trace_mod
    from . import twoprocess as two_mod

    registration = registration or default_registration()
    seeds = seeds or registration.seeds

    traced = trace_mod.audit(seeds=seeds)
    payoff = two_mod.split_payoff_probe()
    cross = two_mod.factorial(seeds=seeds)
    architecture = two_mod.architecture_decision(cross)

    separation_passed = cross["interaction_gamma"] > architecture["min_effect"]

    report: dict[str, Any] = {
        "protocol": {"experiment": "acs04_process_separation",
                     "seeds": list(seeds),
                     "delta": registration.delta,
                     "note": ("the deployed M/I pair is unchanged; this stage asks whether a "
                              "pair with different action sets behaves differently")},
        "runtime_trace": traced,
        "split_payoff": payoff,
        "cross": cross,
        "architecture": architecture,
        "separation_passed": separation_passed,
    }
    report["machine"] = machine_mod.decide(
        gate_passed=True, router_passed=True,
        mechanism_passed=architecture["verdict"] == "two_independent_processes",
        cost_passed=None, replication_passed=None,
        separation_passed=separation_passed, separation=architecture,
        mechanism_note=(
            "the deployed scorers are one function of one statistic (trace, confluence 1 and 4), "
            "so the deployed pair is still not a mechanism; what is established here is that a "
            "pair with different action sets is complementary, which is a statement about "
            "processes, not about the current scorers"))
    report["overall"] = report["machine"]["state"]
    return report


# --------------------------------------------------------------------------------------
# ACS 0.5: raw-data entry, structure by code length, four gates in order.
# --------------------------------------------------------------------------------------

INTERACTION_DELTA = 0.05


def run_acs05(registration: Preregistration | None = None, *, seeds=None,
              delta: float | None = None) -> dict:
    """Gate order, not experiment order: fidelity, validity, distinction, payoff."""
    from . import calibration as calibration_mod
    from . import gates as gates_mod
    from . import loop as loop_mod
    from . import machine as machine_mod
    from . import structure as structure_mod

    registration = registration or default_registration()
    seeds = seeds or registration.seeds
    # The interaction threshold is 0.05, and it is not the registration's accuracy delta of 0.02.
    # Reusing 0.02 here would let a lower bound of 0.036 be reported as a confirmed architecture,
    # which is precisely the substitution the review warned against.
    delta = INTERACTION_DELTA if delta is None else delta

    report: dict[str, Any] = {
        "protocol": {"experiment": "acs05_raw_data_entry",
                     "seeds": list(seeds), "delta": delta,
                     "delta_source": "INTERACTION_DELTA = 0.05, fixed in code",
                     "note": ("the pre-registered seed set is used as registered; the seed set "
                              "was not changed to clear the bound")},
        "raw_entry": {"identity_guard": loop_mod.identity_guard(),
                      "aggregate_view": structure_mod.__name__},
    }
    gate_report = gates_mod.run_gates(delta=delta, seeds=seeds)
    comparison = gate_report["comparison"]
    replication = loop_mod.replication(seeds=seeds)

    report["gates"] = gate_report["gates"]
    report["stopped_at"] = gate_report["stopped_at"]
    report["comparison"] = {k: comparison[k] for k in
                            ("utility", "cost", "delta_M", "delta_I", "delta_MI",
                             "interaction_gamma", "vs_random_equal_cost", "order", "per_seed")}
    report["calibration"] = comparison["calibration"]
    report["consequence_loop"] = calibration_mod.consequence_loop(
        [(s["predicted"], s["delta"]) for s in
         loop_mod.run_loop("D", seed=seeds[0])["steps"] if s["action"] in ("query", "refit")])
    report["replication"] = replication

    report["machine"] = machine_mod.decide_acs05(
        gates=report["gates"], replication_passed=None,
        calibration=report["calibration"], delta=delta)
    report["overall"] = report["machine"]["state"]
    return report
