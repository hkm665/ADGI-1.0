"""Choosing the experiment, not just reading the data.

Six selection rules, one budget, one action space. The rules differ in exactly one respect each, so a
difference between two of them is attributable:

    A  random          uniformly among feasible (variable, value) pairs
    B  fixed order     a pre-written cycle, no data dependence
    C  max disagreement  pick the intervention on which the surviving structures disagree most
    D  max information gain, cost-blind
    E  max information gain per unit cost
    F  autonomous       E + challenge a lone cheap explanation + detect a treatment that did not
                        happen + declare "undecidable" instead of guessing

Two of those extras are the ones that matter in the scenarios with teeth. An effect variable (`z`)
wins on observational fit and can only be overturned by intervening on it, which no cost-blind rule
will choose when it is three times the price and the others look free. And an intervention that
silently did not happen looks like evidence against every surviving hypothesis; a system that
updates on it destroys its own model, while a system that notices the mismatch keeps it.

Scope, stated up front: all interventions here are *simulated*. Nothing in this module licences a
claim about a real system, and ``revision84`` enforces that.
"""
from __future__ import annotations

import dataclasses
import math

from .causal84 import (HYPOTHESES, SCENARIOS, Scenario, accuracy, intervene, observe, survivors)

ALL_CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))


def actions(scenario: Scenario) -> list[tuple]:
    return [(var, value) for var in scenario.interventable for value in (0, 1)]


def predicted_profile(hypothesis: str, variable: str, value: int) -> tuple:
    """What this hypothesis predicts for every cell reachable under do(variable = value)."""
    fn = HYPOTHESES[hypothesis]
    out = []
    for x1, x2 in ALL_CELLS:
        assignment = {"x1": x1, "x2": x2, "z": 0}
        assignment["z"] = 1
        assignment[variable] = value
        out.append(fn(assignment["x1"], assignment["x2"], assignment["z"]))
        assignment["z"] = 0
        out.append(fn(assignment["x1"], assignment["x2"], assignment["z"]))
    return tuple(out)


def information_gain(candidates: list[str], variable: str, value: int) -> float:
    """Reduction in hypothesis entropy if this intervention is run, assuming a clean execution."""
    if len(candidates) <= 1:
        return 0.0
    groups: dict[tuple, int] = {}
    for h in candidates:
        groups[predicted_profile(h, variable, value)] = \
            groups.get(predicted_profile(h, variable, value), 0) + 1
    total = len(candidates)
    remaining = sum(count * math.log2(count) for count in groups.values())
    return math.log2(total) - remaining / total


def disagreement(candidates: list[str], variable: str, value: int) -> float:
    """How much the surviving structures disagree about the outcome, cell by cell."""
    profiles = [predicted_profile(h, variable, value) for h in candidates]
    if len(profiles) <= 1:
        return 0.0
    cells = len(profiles[0])
    spread = 0.0
    for i in range(cells):
        column = [p[i] for p in profiles]
        ones = sum(column) / len(column)
        if 0.0 < ones < 1.0:
            spread += -(ones * math.log2(ones) + (1 - ones) * math.log2(1 - ones))
    return spread


def _choose(arm: str, scenario: Scenario, candidates: list[str], step: int, rng) -> tuple:
    options = actions(scenario)
    if arm == "A":
        return rng.choice(options)
    if arm == "B":
        order = [("x1", 0), ("x1", 1), ("x2", 0), ("x2", 1), ("z", 0), ("z", 1)]
        feasible = [a for a in order if a in options]
        return feasible[step % len(feasible)]
    if arm == "C":
        return max(options, key=lambda a: (disagreement(candidates, *a), -scenario.costs[a[0]]))
    if arm == "D":
        return max(options, key=lambda a: (information_gain(candidates, *a), -scenario.costs[a[0]]))
    # E and F share the cost-aware rule; F differs in what it does with the result
    return max(options, key=lambda a: (information_gain(candidates, *a) / scenario.costs[a[0]],
                                       -scenario.costs[a[0]]))


@dataclasses.dataclass
class Episode:
    scenario: str
    arm: str
    seed: int
    truth: str
    identified: bool
    declared_undecidable: bool
    survivors: list
    cost: int
    interventions: int
    failed_executions_detected: int
    challenged: bool
    trace: list


def run_episode(scenario_name: str, arm: str, seed: int) -> Episode:
    scenario = SCENARIOS[scenario_name]
    rng = __import__("random").Random(3300 + seed + ord(arm) + len(scenario_name))
    observation = observe(scenario, seed)
    candidates = survivors(observation)
    trace = [{"step": 0, "kind": "observe", "survivors": list(candidates)}]
    cost = 0
    steps = 0
    failed = 0
    challenged = False

    def affordable(action) -> bool:
        return cost + scenario.costs[action[0]] <= scenario.budget

    while True:
        options = [a for a in actions(scenario) if affordable(a)]

        # F only: a single, cheap, purely observational explanation is exactly what an effect
        # variable looks like, so it is challenged instead of accepted.
        challenge_now = (arm == "F" and candidates == ["z"] and not challenged)
        if len(candidates) <= 1 and not challenge_now:
            break
        if not options:
            break

        if challenge_now:
            challenged = True
            action = ("z", 1)
        else:
            action = _choose(arm, scenario, candidates, steps, rng)
        if not affordable(action):
            break

        result = intervene(scenario, action[0], action[1], seed + steps)
        cost += result["cost"]
        steps += 1
        batch = result["rows"]

        before = max(accuracy(h, batch) for h in candidates)
        predicted = max(accuracy(h, observation) for h in candidates)
        alternative = max((accuracy(h, batch) for h in HYPOTHESES if h not in candidates),
                          default=0.0)

        # Two different things can make the surviving model look wrong, and they call for opposite
        # responses. If some *other* hypothesis now fits the batch, the world refuted the model and
        # it must be revised. If *nothing* fits, the treatment probably never happened and the
        # evidence must be discarded. F distinguishes them by looking for the alternative; the other
        # arms simply update. Note F never reads result["applied"]: it has to infer.
        refutation = alternative >= 0.65 and alternative > before + 0.10
        mismatch = bool(before < predicted - 0.10 and not refutation)
        if arm == "F" and mismatch:
            failed += 1
            trace.append({"step": steps, "kind": "mismatch", "action": list(action),
                          "cost": result["cost"], "note": "prediction contradicted the batch; "
                                                          "treated as an execution failure, not "
                                                          "as evidence"})
            retry = intervene(scenario, action[0], action[1], seed + steps + 100)
            cost += retry["cost"]
            if retry["applied"]:
                candidates = survivors(retry["rows"], candidates)
                trace.append({"step": steps, "kind": "retry", "action": list(action),
                              "survivors": list(candidates)})
            else:
                trace.append({"step": steps, "kind": "retry_failed", "action": list(action)})
            continue

        if challenge_now:
            # challenging the accepted explanation re-opens the whole hypothesis set on the new
            # evidence; it is not an elimination against a single rival
            candidates = survivors(batch)
            trace.append({"step": steps, "kind": "challenge", "action": list(action),
                          "cost": result["cost"], "survivors": list(candidates)})
            continue

        new_candidates = [h for h in candidates if h in survivors(batch, candidates)]

        # A treatment that did not take leaves a perfectly well-formed but uninformative batch:
        # nothing gets eliminated. F reads that as "this experiment told me nothing" and repeats it,
        # instead of spending the rest of the budget on experiments of the same kind.
        if arm == "F" and set(new_candidates) == set(candidates) and affordable(action):
            failed += 1
            trace.append({"step": steps, "kind": "uninformative", "action": list(action),
                          "cost": result["cost"], "note": "no hypothesis was separated; repeating"})
            retry = intervene(scenario, action[0], action[1], seed + steps + 100)
            cost += retry["cost"]
            new_candidates = [h for h in candidates if h in survivors(retry["rows"], candidates)]
            trace.append({"step": steps, "kind": "retry", "action": list(action),
                          "survivors": list(new_candidates)})

        candidates = new_candidates
        trace.append({"step": steps, "kind": "intervene", "action": list(action),
                      "cost": result["cost"], "applied": result["applied"],
                      "survivors": list(candidates)})

    identified = candidates == [scenario.truth]
    # only F is allowed to say "these data cannot decide"
    undecidable = bool(arm == "F" and len(candidates) > 1)
    trace.append({"step": steps, "kind": "stop", "survivors": list(candidates),
                  "identified": identified, "declared_undecidable": undecidable})
    return Episode(scenario_name, arm, seed, scenario.truth, identified, undecidable,
                   list(candidates), cost, steps, failed, challenged, trace)


def evaluate(seed: int) -> dict:
    rows = []
    for name in SCENARIOS:
        for arm in "ABCDEF":
            episode = run_episode(name, arm, seed)
            rows.append({"scenario": name, "arm": arm, "truth": episode.truth,
                         "identified": episode.identified,
                         "abstained": episode.declared_undecidable,
                         "survivors": episode.survivors, "cost": episode.cost,
                         "interventions": episode.interventions,
                         "failed_detected": episode.failed_executions_detected,
                         "challenged": episode.challenged})
    return {"seed": seed, "rows": rows}


def score(rows) -> dict:
    """Identification rate per arm, plus the cost it took, plus how often it guessed wrongly."""
    out = {}
    for arm in "ABCDEF":
        subset = [r for r in rows if r["arm"] == arm]
        identified = [r for r in subset if r["identified"]]
        abstained = [r for r in subset if r["abstained"]]
        wrong = [r for r in subset if not r["identified"] and not r["abstained"]
                 and r["scenario"] != "unidentifiable"]
        out[arm] = {"identification_rate": len(identified) / len(subset),
                    "abstention_rate": len(abstained) / len(subset),
                    "confidently_wrong": len(wrong),
                    "mean_cost": sum(r["cost"] for r in subset) / len(subset),
                    "mean_cost_when_identified": (sum(r["cost"] for r in identified) /
                                                  len(identified)) if identified else None,
                    "failed_detected": sum(r["failed_detected"] for r in subset)}
    return out