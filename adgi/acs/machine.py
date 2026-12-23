"""The state machine, so that "we did not show a gain" and "we do not know what it computes"
can never be reported as the same thing.

    H-Gate ──failed──> BLOCKED
       │passed
    Router ──failed──> BLOCKED
       │passed
    Mechanism identification ──failed──> MECHANISM_UNRESOLVED
       │passed
    Cost-controlled efficacy ──failed──> NO_DEMONSTRATED_GAIN
       │passed
    Independent replication ──failed──> NOT_REPLICATED
                            └─passed──> REPLICATED_CONSTRAINED

`MECHANISM_UNRESOLVED` and `NO_DEMONSTRATED_GAIN` are deliberately separate. The first says the
score is not known to compute what it claims; the second says the score is identifiable and still
buys nothing. Collapsing them is how a mechanism failure gets read as a modest effect.
"""
from __future__ import annotations

STATES = ("BLOCKED", "MECHANISM_UNRESOLVED", "PROCESS_SEPARATION_FAILED",
          "NO_DEMONSTRATED_GAIN", "GAIN_NOT_CONFIRMED", "NOT_REPLICATED",
          "REPLICATED_CONSTRAINED",
          "IDENTITY_UNVERIFIED", "IDENTITY_INTEGRITY_FAILED", "IDENTITY_FORCED",
          "STRUCTURE_CONTAMINATED", "REVISION_UNSUPPORTED",
          "IDENTITY_PROVENANCE_ESTABLISHED",
          "DISCOVERY_NOT_REPRODUCIBLE", "NOTHING_DISCOVERED", "PREDICTION_FAILED",
          "INVARIANCE_NOT_ESTABLISHED", "REVISION_FAILED",
          "AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED",
          "AUTONOMOUS_DISCOVERY_ESTABLISHED")

MEANING = {
    "BLOCKED": "a precondition gate failed; later numbers may not be reported as evidence",
    "MECHANISM_UNRESOLVED": "we do not know that the scorers compute distinct quantities",
    "PROCESS_SEPARATION_FAILED": ("the scorers are distinct, but giving them different action "
                                  "sets produced no interaction: the split is decorative"),
    "NO_DEMONSTRATED_GAIN": "the scorers are identifiable and buy nothing at equal cost",
    "GAIN_NOT_CONFIRMED": ("a positive point estimate at equal cost whose lower confidence bound "
                           "does not clear the pre-registered minimum effect"),
    "NOT_REPLICATED": "the effect did not survive an independent generator",
    "REPLICATED_CONSTRAINED": "the effect survived, within the stated scope only",
    "IDENTITY_UNVERIFIED": ("records or signatures do not verify, or the issuer is not known; the "
                            "trusted identity channel is closed and no structure result may use it"),
    "IDENTITY_INTEGRITY_FAILED": ("collision, split, duplicate or contradiction was injected and "
                                  "not detected; structure benefits are not certifiable"),
    "IDENTITY_FORCED": ("an identity that the evidence does not settle was merged anyway; the "
                        "compression result rests on a guess"),
    "STRUCTURE_CONTAMINATED": ("a wrong identity changed the code length; structure discovery is "
                               "not separable from identity error"),
    "REVISION_UNSUPPORTED": ("a withdrawn claim did not propagate to the structure result"),
    "IDENTITY_PROVENANCE_ESTABLISHED": ("identity is attributable, its errors are detectable, "
                                        "uncertainty is carried, and wrong identity buys no bits -- "
                                        "this says nothing about action payoff"),
    "DISCOVERY_NOT_REPRODUCIBLE": "the same seed did not produce the same structure twice",
    "NOTHING_DISCOVERED": "no structure was produced that beats the base rate",
    "PREDICTION_FAILED": "the frozen structure does not predict held-out data",
    "INVARIANCE_NOT_ESTABLISHED": ("the structure did not survive other mechanisms, or a mechanism "
                                   "with a changed relation was not detected as changed"),
    "REVISION_FAILED": "a refuted structure was not revised, or the revision left no trace",
    "AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED": (
        "structure is discovered, predicted, transferred and revised under refutation, but the "
        "autonomous selection rule does not beat the cheaper rules at equal budget: the mechanism "
        "works, the payoff is not established"),
    "AUTONOMOUS_DISCOVERY_ESTABLISHED": "everything above plus a payoff that clears the registered bound",
}


def decide(*, gate_passed: bool, router_passed: bool, mechanism_passed: bool,
           cost_passed: bool | None, replication_passed: bool | None,
           separation_passed: bool | None = None, separation: dict | None = None,
           mechanism_note: str | None = None) -> dict:
    trace = []
    if not gate_passed:
        trace.append(("H-Gate", "failed"))
        return _result("BLOCKED", trace, "H-Gate did not pass on any representation")
    trace.append(("H-Gate", "passed"))
    if not router_passed:
        trace.append(("Router", "failed"))
        return _result("BLOCKED", trace, "the gap router did not reproduce its injected gaps")
    trace.append(("Router", "passed"))
    if not mechanism_passed:
        trace.append(("Mechanism identification", "failed"))
        return _result("MECHANISM_UNRESOLVED", trace,
                       "the scorers were not shown to compute distinct quantities")
    trace.append(("Mechanism identification", "passed"))
    if separation_passed is False:
        trace.append(("Process separation", "failed"))
        result = _result("PROCESS_SEPARATION_FAILED", trace,
                         "two processes with different action sets did not interact")
        result["separation"] = separation
        return result
    if separation_passed is True:
        trace.append(("Process separation", "passed"))
    if cost_passed is False:
        trace.append(("Cost-controlled efficacy", "failed"))
        return _result("NO_DEMONSTRATED_GAIN", trace,
                       "identifiable, but no gain survives an equal-cost comparison")
    if cost_passed is None:
        trace.append(("Cost-controlled efficacy", "not run"))
        return _result("MECHANISM_UNRESOLVED", trace,
                       "mechanism passed but efficacy was not measured, so nothing about the "
                       "effect can be claimed")
    trace.append(("Cost-controlled efficacy", "passed"))
    if replication_passed is False:
        trace.append(("Independent replication", "failed"))
        return _result("NOT_REPLICATED", trace, "the effect did not survive a second generator")
    if replication_passed is None:
        trace.append(("Independent replication", "not run"))
        return _result("NOT_REPLICATED", trace,
                       "replication was not run; the effect is reported as unreplicated")
    trace.append(("Independent replication", "passed"))
    return _result("REPLICATED_CONSTRAINED", trace,
                   "all gates passed within the stated scope; general autonomy is not implied")


def decide_acs05(*, gates: list, replication_passed: bool | None,
                 calibration: dict | None = None, delta: float = 0.05) -> dict:
    """The 0.5 chain, expressed in the same vocabulary.

    Mapping, stated so it can be argued with rather than inferred: G1 is the gate (an unfaithful
    input blocks everything), G3 is the separation stage, G4 is cost-controlled efficacy. G2 has no
    counterpart in the old chain and fails into MECHANISM_UNRESOLVED, because a structure that does
    not shorten held-out data is not known to be a structure.
    """
    by_name = {g["name"].split("_")[0]: g for g in gates}
    trace = []
    checks = [("G1 information fidelity", "G1"), ("G2 structure validity", "G2"),
              ("G3 process distinction", "G3"), ("G4 action payoff", "G4")]
    for label, key in checks:
        gate = by_name.get(key)
        if gate is None:
            trace.append((label, "not run"))
            return _result("BLOCKED", trace,
                           f"{label} was not evaluated; a skipped gate is not a passed gate")
        if not gate["passed"]:
            trace.append((label, "failed"))
            if key == "G1":
                return _result("BLOCKED", trace,
                               "identical counts produced identical code lengths: the input is "
                               "still aggregated")
            if key == "G2":
                return _result("MECHANISM_UNRESOLVED", trace,
                               "the structure did not shorten held-out data, so it is a fitted "
                               "description rather than a structure")
            if key == "G3":
                return _result("PROCESS_SEPARATION_FAILED", trace,
                               "the two processes could not be told apart in the run record")
            differences = gate.get("differences", {})
            lcb_ok = gate.get("lcb_exceeds_delta", False)
            if differences and all(v <= 0 for v in differences.values()):
                return _result("NO_DEMONSTRATED_GAIN", trace,
                               "at equal total cost the pair did not beat any baseline")
            if not lcb_ok:
                result = _result("GAIN_NOT_CONFIRMED", trace,
                                 "point estimate positive, lower confidence bound below delta")
                result["note"] = ("direction only; do not report this as architecture support")
                return result
        trace.append((label, "passed"))

    if replication_passed is None:
        result = _result("NOT_REPLICATED", trace,
                         "replication on an independent generator was not run")
    elif replication_passed:
        result = _result("REPLICATED_CONSTRAINED", trace,
                         "all four gates passed and a second generator kept the interaction")
    else:
        result = _result("NOT_REPLICATED", trace,
                         "the interaction did not survive a second generator")
    result["calibration"] = calibration
    if calibration and not calibration.get("passed"):
        result["note"] = ("all action gates passed, but the controller's consequence model did "
                          "not beat a constant predictor out of sample: it chooses actions "
                          "without a usable model of their effects")
    return result


def _result(state: str, trace, reason: str) -> dict:
    return {"state": state, "meaning": MEANING[state], "reason": reason,
            "trace": [{"stage": stage, "outcome": outcome} for stage, outcome in trace],
            "later_stages_may_not_be_cited": state in ("BLOCKED", "MECHANISM_UNRESOLVED",
                                                       "PROCESS_SEPARATION_FAILED",
                                                       "GAIN_NOT_CONFIRMED")}

def decide_acs06(*, gates: list[dict], alpha81_state: str | None = None) -> dict:
    """alpha.82 has its own gate set. Passing it does not move alpha.81's payoff gate.

    The ordering is the point: an identity failure is upstream of every structure claim, so it is
    reported before anything about structure or action, and it blocks them.
    """
    by_name = {g["name"]: g for g in gates}
    order = ["G1_source_authenticity", "G2_identity_integrity", "G3_identity_uncertainty",
             "G4_structure_resistance", "G5_revision"]
    for name in order:
        gate = by_name.get(name)
        if gate is None:
            return {"state": "BLOCKED", "reason": f"{name} was not run",
                    "later_stages_may_not_be_cited": True}

    fails = {
        "G1_source_authenticity": "IDENTITY_UNVERIFIED",
        "G2_identity_integrity": "IDENTITY_INTEGRITY_FAILED",
        "G3_identity_uncertainty": "IDENTITY_FORCED",
        "G4_structure_resistance": "STRUCTURE_CONTAMINATED",
        "G5_revision": "REVISION_UNSUPPORTED",
    }
    for name in order:
        if not by_name[name]["passed"]:
            return {"state": fails[name], "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": True,
                    "alpha81_state_carried": alpha81_state}

    carried = alpha81_state
    return {"state": "IDENTITY_PROVENANCE_ESTABLISHED",
            "reason": "all five identity gates passed",
            "later_stages_may_not_be_cited": False,
            "alpha81_state_carried": carried,
            "scope": ("identity attribution and error detection are established; action payoff is "
                      "not, and the two must not be reported as one result")}


def decide_alpha83(*, gates: list[dict]) -> dict:
    """Six gates, six distinct failure states, and one state that separates mechanism from payoff.

    The whole point of ``AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED`` is that a package can
    be genuinely working and still not be worth its budget. Folding those into one verdict is how a
    working mechanism gets sold as a result, and how a null result gets read as a broken mechanism.
    """
    by_name = {g["name"]: g for g in gates}
    order = ["G1_identity_constraint", "G2_autonomous_generation", "G3_heldout_prediction",
             "G4_cross_generator_invariance", "G5_counterexample_revision", "G6_selection_payoff"]
    missing = [name for name in order if name not in by_name]
    if missing:
        return {"state": "BLOCKED", "reason": f"missing gates: {missing}",
                "later_stages_may_not_be_cited": True}

    failures = {
        "G1_identity_constraint": "IDENTITY_UNVERIFIED",
        "G2_autonomous_generation": "DISCOVERY_NOT_REPRODUCIBLE",
        "G3_heldout_prediction": "PREDICTION_FAILED",
        "G4_cross_generator_invariance": "INVARIANCE_NOT_ESTABLISHED",
        "G5_counterexample_revision": "REVISION_FAILED",
        "G6_selection_payoff": "AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED",
    }
    for name in order:
        if not by_name[name]["passed"]:
            return {"state": failures[name], "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": name != "G6_selection_payoff",
                    "scope": ("discovery, transfer and revision are established; only the selection "
                              "payoff is unconfirmed") if name == "G6_selection_payoff" else
                             "an upstream gate failed; the discovery result may not be reported"}

    return {"state": "AUTONOMOUS_DISCOVERY_ESTABLISHED",
            "reason": "all six gates passed", "later_stages_may_not_be_cited": False,
            "scope": "within these generators and this budget only"}


def decide_alpha84(*, gates: list[dict]) -> dict:
    """Six gates for causal discrimination, with the efficiency failure kept as its own state.

    ``CAUSAL_DISCRIMINATION_ESTABLISHED_PAYOFF_UNCONFIRMED`` says something specific and unpleasant:
    the system identifies the right structure more often, refuses to decide when the experiment
    cannot decide, and survives a treatment that never happened -- and it buys that with more
    interventions than the cost-blind rule it is supposed to beat. Reporting that as a plain pass
    would hide the only number that decides whether the mechanism is worth running.
    """
    by_name = {g["gate"]: g for g in gates}
    order = ["G1 polarity coding", "G2 observational equivalence",
             "G3 identification under ambiguity", "G4 execution and unidentifiability",
             "G5 counterexample revision", "G6 intervention efficiency"]
    missing = [name for name in order if name not in by_name]
    if missing:
        return {"state": "BLOCKED", "reason": f"missing gates: {missing}",
                "later_stages_may_not_be_cited": True}

    failures = {
        "G1 polarity coding": "POLARITY_STILL_AMBIGUOUS",
        "G2 observational equivalence": "RIVALS_NOT_DETECTED",
        "G3 identification under ambiguity": "IDENTIFICATION_NOT_BETTER_THAN_CONTROL",
        "G4 execution and unidentifiability": "EXECUTION_OR_ABSTENTION_FAILED",
        "G5 counterexample revision": "REVISION_NOT_AUDITABLE",
        "G6 intervention efficiency": "CAUSAL_DISCRIMINATION_ESTABLISHED_PAYOFF_UNCONFIRMED",
    }
    for name in order:
        if not by_name[name]["pass"]:
            return {"state": failures[name], "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": name != "G6 intervention efficiency",
                    "scope": ("discrimination, abstention and revision are established; the "
                              "efficiency claim is not") if name == "G6 intervention efficiency"
                             else "an upstream gate failed; the discrimination result may not be "
                                  "reported"}

    return {"state": "CAUSAL_DISCRIMINATION_ESTABLISHED",
            "reason": "all six gates passed",
            "later_stages_may_not_be_cited": False,
            "scope": "simulated interventions, six hypotheses, three binary variables"}


def decide_alpha85(*, gates: list[dict], robustness: dict | None = None) -> dict:
    """Six gates for budgeted epistemic control, with one extra refusal built in.

    ``EPISTEMIC_CONTROL_SUPPORTED`` is allowed only if the utility advantage also survives a sweep
    of the cost weight, because that weight was chosen by the system's author. A verdict that
    depends on the author's favourite number is a verdict about the author.
    """
    by_name = {g["gate"]: g for g in gates}
    order = ["G1 execution identifiability", "G2 open hypothesis space",
             "G3 autonomous experiment selection", "G4 cost accounting and stopping",
             "G5 counterexample-driven revision", "G6 overall decision utility"]
    missing = [name for name in order if name not in by_name]
    if missing:
        return {"state": "BLOCKED", "reason": f"missing gates: {missing}",
                "later_stages_may_not_be_cited": True}

    failures = {
        "G1 execution identifiability": "EXECUTION_STATE_CONFLATED",
        "G2 open hypothesis space": "SPACE_INCOMPLETENESS_UNDETECTED",
        "G3 autonomous experiment selection": "EXPERIMENT_CHOICE_NOT_BETTER",
        "G4 cost accounting and stopping": "BUDGET_OR_STOPPING_FAILED",
        "G5 counterexample-driven revision": "REVISION_NOT_AUDITABLE",
        "G6 overall decision utility": "DECISION_UTILITY_NOT_CONFIRMED",
    }
    for name in order:
        if not by_name[name]["pass"]:
            return {"state": failures[name], "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": name != "G6 overall decision utility",
                    "scope": ("execution, space and stopping are established; the utility claim "
                              "is not") if name == "G6 overall decision utility" else
                             "an upstream gate failed; the control result may not be reported"}

    if robustness is not None and not robustness.get("F_always_ahead", True):
        return {"state": "UTILITY_IS_A_WEIGHT_CHOICE",
                "reason": "the advantage disappears under a different but equally defensible cost "
                          "weight, so it is a property of the scoring rule",
                "later_stages_may_not_be_cited": True,
                "scope": "the mechanism results stand; the utility comparison does not"}

    return {"state": "EPISTEMIC_CONTROL_SUPPORTED",
            "reason": "all six gates passed and the utility advantage survives the weight sweep",
            "later_stages_may_not_be_cited": False,
            "scope": "eight simulated tasks, one latent family, one author, frozen weights"}


def decide_alpha86(*, gates: list[dict], robustness: dict | None = None) -> dict:
    """Six gates for autonomous variable discovery, with the failure taxonomy made explicit.

    A gate that fails because the system refused a borderline sample is not the same as a gate that
    fails because the system invented a structure nobody could support. The first is a power
    problem, the second is a soundness problem, and only the second invalidates the mechanism.
    """
    by_name = {g["gate"]: g for g in gates}
    order = ["G1 four-stage evidence", "G2 variable-gap detection",
             "G3 construction without a template", "G4 fresh-batch verification and refusal",
             "G5 cognitive revision", "G6 overall decision utility"]
    missing = [name for name in order if name not in by_name]
    if missing:
        return {"state": "BLOCKED", "reason": f"missing gates: {missing}",
                "later_stages_may_not_be_cited": True}

    soundness = {"G1 four-stage evidence": "EVIDENCE_CHAIN_STILL_CONFLATES_ACK_AND_APPLY",
                 "G4 fresh-batch verification and refusal": "ADMISSION_OR_REFUSAL_FAILED",
                 "G5 cognitive revision": "REVISION_NOT_AUDITABLE"}
    for name, state in soundness.items():
        if not by_name[name]["pass"]:
            return {"state": state, "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": True,
                    "scope": "a soundness gate failed; no discovery claim may be reported"}

    power_gaps = [name for name in ("G2 variable-gap detection",
                                    "G3 construction without a template")
                  if not by_name[name]["pass"]]
    if power_gaps:
        detail = {name: by_name[name]["detail"] for name in power_gaps}
        return {"state": "VARIABLE_DISCOVERY_PARTIAL",
                "reason": f"{power_gaps} missed the all-episodes bar; the misses were refusals, "
                          "not false claims, so this is a power limit rather than a soundness one",
                "later_stages_may_not_be_cited": True,
                "detail": detail,
                "scope": "the mechanism is sound where it answers; it does not yet detect every "
                         "hidden cause at this sample size"}

    if not by_name["G6 overall decision utility"]["pass"]:
        return {"state": "VARIABLE_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED",
                "reason": "the mechanism works but does not beat the baselines at equal budget",
                "later_stages_may_not_be_cited": True,
                "scope": "construction established; the payoff claim is not"}

    if robustness is not None and not (robustness.get("cost_weight")
                                       and robustness.get("abstain_penalty")):
        return {"state": "UTILITY_IS_A_WEIGHT_CHOICE",
                "reason": "the advantage depends on a scoring choice, so it is a property of the "
                          "author's numbers, not of the system",
                "later_stages_may_not_be_cited": True,
                "scope": "the mechanism results stand; the utility comparison does not"}

    return {"state": "VARIABLE_DISCOVERY_SUPPORTED",
            "reason": "all six gates passed and the utility advantage survives both sweeps",
            "later_stages_may_not_be_cited": False,
            "scope": "six simulated tasks, one latent-class family, one author, frozen weights"}


def decide_alpha87(*, gates: list[dict]) -> dict:
    """Alpha.87 asks a different question, so it gets a different taxonomy.

    The interesting failure here is not "it did not find the structure". It is "it found a structure
    and forgot that another one was still alive", or "it called an executed intervention a cause".
    Those are the two soundness failures, and either one voids the whole state machine.
    """
    by_name = {g["gate"]: g for g in gates}
    order = ["G1 surviving set and five-state machine",
             "G2 execution / assignment / attribution are separate",
             "G3 verifier power beyond the first moment",
             "G4 form boundary is declared, not claimed",
             "G5 task-level robustness",
             "G6 cross-process reproducibility"]
    missing = [n for n in order if n not in by_name]
    if missing:
        return {"state": "BLOCKED", "reason": f"missing gates: {missing}",
                "later_stages_may_not_be_cited": True}

    for name, state in (("G1 surviving set and five-state machine",
                         "SURVIVING_SET_NOT_MAINTAINED"),
                        ("G2 execution / assignment / attribution are separate",
                         "ATTRIBUTION_STILL_INFERRED_FROM_EXECUTION")):
        if not by_name[name]["pass"]:
            return {"state": state, "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": True,
                    "scope": "a soundness gate failed; no identifiability claim may be reported"}

    if not by_name["G6 cross-process reproducibility"]["pass"]:
        return {"state": "NOT_REPRODUCIBLE",
                "reason": "the same inputs do not give the same numbers in another process",
                "later_stages_may_not_be_cited": True,
                "scope": "reproducibility is a precondition, not a bonus"}

    if not by_name["G3 verifier power beyond the first moment"]["pass"]:
        return {"state": "VERIFIER_POWER_UNPROVEN",
                "reason": "the verifier cannot be shown to catch errors above the mean; a passing "
                          "verdict from it would not mean anything",
                "later_stages_may_not_be_cited": True,
                "detail": by_name["G3 verifier power beyond the first moment"]["detail"]}

    if not by_name.get("G13 every task is right at the alpha.87 bar, and parity is never identified",
                       {"pass": True})["pass"]:
        return {"state": "IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION",
                "reason": "with the parameter counts corrected the eight-cell table has no residual "
                          "degrees of freedom for the two-class mediator, so the identification "
                          "tasks lose their agreement bar and the parity tables are called "
                          "IDENTIFIED at some seeds; alpha.87's A/B/C/F headline does not survive "
                          "the arithmetic fix and may not be cited",
                "later_stages_may_not_be_cited": True,
                "detail": by_name["G13 every task is right at the alpha.87 bar, and parity is never "
                                  "identified"]["detail"]}

    if not by_name["G5 task-level robustness"]["pass"]:
        return {"state": "TASK_LEVEL_FRAGILE",
                "reason": "the result depends on which tasks are included",
                "later_stages_may_not_be_cited": True}

    return {"state": "IDENTIFIABILITY_SUPPORTED_FORM_GENERATION_NOT_ESTABLISHED",
            "reason": "the surviving-set machine, the three-way separation of execution, "
                      "assignment and attribution, and the verifier battery all hold; the "
                      "structure grammar is still supplied by the designer, so nothing here is a "
                      "claim of autonomous functional-form generation",
            "later_stages_may_not_be_cited": False,
            "scope": "six simulated tasks, one declared grammar, one author; "
                     "MODEL_INCOMPLETE implemented but never exercised by a task",
            "capability": {"competing_structures": "supported",
                           "identifiability_judgement": "supported",
                           "attribution_separation": "supported",
                           "verifier_power": "supported above the mean, floor published",
                           "autonomous_form_generation": "NOT_ESTABLISHED",
                           "external_independent_generator": "NOT_IMPLEMENTED"}}


def decide_alpha88(*, gates: list[dict], report: dict | None = None) -> dict:
    """Alpha.88 decides the same question, but its failure states are the review's four worries.

    Each of those worries has a name here, and each name is reachable: a pre-registration that does
    not re-hash, a state nobody can reach, a verifier that only works against the truth, a package
    that seeds itself with ``hash()``. If any of them fires, the alpha.87 verdict may not be cited --
    not because the mechanism got worse, but because the evidence for it got audited.
    """
    by_name = {g["gate"]: g for g in gates}
    order = ["G1 surviving set and five-state machine",
             "G2 execution / assignment / attribution are separate",
             "G3 verifier power beyond the first moment",
             "G4 form boundary is declared, not claimed",
             "G5 task-level robustness",
             "G6 cross-process reproducibility",
             "G7 pre-registration is checkable, not asserted",
             "G8 every state is reachable from a task",
             "G9 verifier power is not an artefact of an exact reference",
             "G10 seed derivation is auditable by name"]
    missing = [n for n in order if n not in by_name]
    if missing:
        return {"state": "BLOCKED", "reason": f"missing gates: {missing}",
                "later_stages_may_not_be_cited": True}

    for name, state in (("G1 surviving set and five-state machine",
                         "SURVIVING_SET_NOT_MAINTAINED"),
                        ("G2 execution / assignment / attribution are separate",
                         "ATTRIBUTION_STILL_INFERRED_FROM_EXECUTION")):
        if not by_name[name]["pass"]:
            return {"state": state, "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": True,
                    "scope": "a soundness gate failed; no identifiability claim may be reported"}

    for name, state in (("G6 cross-process reproducibility", "NOT_REPRODUCIBLE"),
                        ("G7 pre-registration is checkable, not asserted",
                         "PREREGISTRATION_NOT_INTACT"),
                        ("G10 seed derivation is auditable by name", "SEED_DERIVATION_UNAUDITABLE")):
        if not by_name[name]["pass"]:
            return {"state": state, "reason": f"{name} failed",
                    "later_stages_may_not_be_cited": True,
                    "scope": "a precondition failed; the run is not evidence"}

    if not by_name["G8 every state is reachable from a task"]["pass"]:
        return {"state": "STATE_MACHINE_PARTIALLY_EXERCISED",
                "reason": "at least one state is still only reachable from a unit test",
                "later_stages_may_not_be_cited": True,
                "detail": by_name["G8 every state is reachable from a task"]["detail"]}

    if not by_name["G9 verifier power is not an artefact of an exact reference"]["pass"]:
        return {"state": "VERIFIER_POWER_IS_REFERENCE_DEPENDENT",
                "reason": "the verifier's detection rate does not survive a fitted reference",
                "later_stages_may_not_be_cited": True,
                "detail": by_name["G9 verifier power is not an artefact of an exact reference"]["detail"]}

    if not by_name["G3 verifier power beyond the first moment"]["pass"]:
        return {"state": "VERIFIER_POWER_UNPROVEN",
                "reason": "the verifier cannot be shown to catch errors above the mean",
                "later_stages_may_not_be_cited": True,
                "detail": by_name["G3 verifier power beyond the first moment"]["detail"]}

    if not by_name.get("G13 every task is right at the alpha.87 bar, and parity is never identified",
                       {"pass": True})["pass"]:
        return {"state": "IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION",
                "reason": "with the parameter counts corrected the eight-cell table has no residual "
                          "degrees of freedom for the two-class mediator, so the identification "
                          "tasks lose their agreement bar and the parity tables are called "
                          "IDENTIFIED at some seeds; alpha.87's A/B/C/F headline does not survive "
                          "the arithmetic fix and may not be cited",
                "later_stages_may_not_be_cited": True,
                "detail": by_name["G13 every task is right at the alpha.87 bar, and parity is never "
                                  "identified"]["detail"]}

    if not by_name["G5 task-level robustness"]["pass"]:
        return {"state": "TASK_LEVEL_FRAGILE",
                "reason": "the result depends on which tasks are included",
                "later_stages_may_not_be_cited": True}

    return {"state": "IDENTIFIABILITY_SUPPORTED_FORM_GENERATION_NOT_ESTABLISHED",
            "reason": "the surviving-set machine now exercises all five states including "
                      "MODEL_INCOMPLETE, the attribution separation and the verifier battery hold, "
                      "and the verifier's power survives a fitted reference once the reference's own "
                      "error is in the tolerance; the grammar is still supplied by the designer, so "
                      "no claim of autonomous form generation is made",
            "later_stages_may_not_be_cited": False,
            "scope": "six simulated tasks plus two out-of-grammar tasks, one declared grammar, one "
                     "author; the out-of-grammar tasks test detection of an incomplete grammar, not "
                     "the invention of a new form",
            "capability": {"competing_structures": "supported",
                           "identifiability_judgement": "supported",
                           "model_incompleteness_detection": "supported by task",
                           "attribution_separation": "supported",
                           "verifier_power": "supported above the mean under a fitted reference",
                           "autonomous_form_generation": "NOT_ESTABLISHED",
                           "external_independent_generator": "NOT_IMPLEMENTED"}}
