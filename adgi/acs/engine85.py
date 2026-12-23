"""The episode: a task, a budget, an audit channel, and six ways of deciding what to do next.

Nothing here decides *what is true*. It decides *what to do*, and then records what that decision
cost, whether the experiment happened, and whether anyone is entitled to conclude anything.
"""
from __future__ import annotations

import dataclasses
import math
import random

from . import audit85, budget85, openworld85

ALL_CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))
VALUE_OF_RESOLUTION = 6.0          # pre-registered: one budget unit buys the same as 6 utility units
ARMS = "ABCDEF"


@dataclasses.dataclass(frozen=True)
class Row:
    x1: int
    x2: int
    y: int
    z: int


@dataclasses.dataclass(frozen=True)
class Task:
    name: str
    kind: str                      # deterministic | confounded
    truth: str                     # a DETERMINISTIC name, or "latent"
    support: tuple
    noise: float
    costs: dict
    budget: int
    interventable: tuple
    exec_fail: float = 0.0
    audit: str = "complete"
    audit_loss: float = 0.0
    z_mode: str = "random"
    frozen: tuple = ()
    latent: tuple = (0.85, 0.85)   # (q, r) when kind == "confounded"
    question: str = ""


TASKS = {
    "equivalence": Task("equivalence", "deterministic", "xor(x1,x2)", ((0, 0), (0, 1), (1, 0)),
                        0.02, {"x1": 1, "x2": 1, "z": 1}, 4, ("x1", "x2"),
                        question="xor and or are identical on the observable cells"),
    "decoy": Task("decoy", "deterministic", "xor(x1,x2)", ((0, 0), (0, 1), (1, 0), (1, 1)),
                  0.25, {"x1": 1, "x2": 1, "z": 3}, 6, ("x1", "x2", "z"), z_mode="effect_of_y",
                  question="an effect of y explains the observations better than the cause"),
    "silent_failure": Task("silent_failure", "deterministic", "xor(x1,x2)",
                           ((0, 0), (0, 1), (1, 0)), 0.02, {"x1": 1, "x2": 1, "z": 1}, 8,
                           ("x1", "x2"), exec_fail=0.5, audit="lossy", audit_loss=0.4,
                           question="half the treatments silently do not happen and the record is "
                                    "lossy"),
    "unidentifiable": Task("unidentifiable", "deterministic", "xor(x1,x2)", ((0, 0), (0, 1)),
                           0.0, {"x1": 1, "x2": 1, "z": 1}, 4, ("x2",), frozen=("x1",),
                           question="x1 never varies; xor and x2 agree everywhere reachable"),
    "confounded": Task("confounded", "confounded", "latent", ((0, 0), (0, 1), (1, 0), (1, 1)),
                       0.0, {"x1": 1, "x2": 1, "z": 1}, 8, ("x1", "x2"),
                       question="an unobserved common cause drives both x1 and y; nothing in the "
                                "initial space can be right"),
    "settled": Task("settled", "deterministic", "xor(x1,x2)", ((0, 0), (0, 1), (1, 0), (1, 1)),
                    0.02, {"x1": 1, "x2": 1, "z": 1}, 4, ("x1", "x2"),
                    question="the observations already settle it; any experiment is waste"),
    "audit_absent": Task("audit_absent", "deterministic", "xor(x1,x2)",
                         ((0, 0), (0, 1), (1, 0)), 0.02, {"x1": 1, "x2": 1, "z": 1}, 8,
                         ("x1", "x2"), exec_fail=0.45, audit="absent",
                         question="treatments fail and there is no record that could certify one"),
    "expensive": Task("expensive", "deterministic", "xor(x1,x2)", ((0, 0), (0, 1), (1, 0)),
                      0.02, {"x1": 8, "x2": 8, "z": 8}, 10, ("x1", "x2"),
                      question="the only separating experiments cost more than the answer is worth"),
}


def _z(rng, y, mode):
    if mode == "effect_of_y":
        return y if rng.random() < 0.90 else 1 - y
    return rng.randint(0, 1)


def observe(task: Task, seed: int, n: int = 240) -> list[Row]:
    rng = random.Random(5100 + seed + len(task.name))
    rows = []
    for _ in range(n):
        x1, x2 = rng.choice(task.support)
        if "x1" in task.frozen:
            x1 = 0
        if task.kind == "confounded":
            q, r = task.latent
            u = rng.randint(0, 1)
            x1 = u if rng.random() < q else 1 - u
            y = u if rng.random() < r else 1 - u
        else:
            fn = openworld85.DETERMINISTIC[task.truth]
            y = fn(x1, x2, 0)
            if rng.random() < task.noise:
                y = 1 - y
        rows.append(Row(x1, x2, y, _z(rng, y, task.z_mode)))
    return rows


def run_do(task: Task, variable: str, value: int, seed: int, n: int = 140):
    rng = random.Random(5200 + seed + 13 * len(variable) + 7 * value)
    applied = rng.random() >= task.exec_fail
    rows = []
    for _ in range(n):
        assignment = {v: 0 if v in task.frozen else rng.randint(0, 1) for v in ("x1", "x2", "z")}
        if applied:
            assignment[variable] = value
        if task.kind == "confounded":
            q, r = task.latent
            u = rng.randint(0, 1)
            if applied and variable == "x1":
                x1 = value
            else:
                x1 = u if rng.random() < q else 1 - u
            y = u if rng.random() < r else 1 - u
            rows.append(Row(x1, assignment["x2"], y, _z(rng, y, task.z_mode)))
            continue
        fn = openworld85.DETERMINISTIC[task.truth]
        y = fn(assignment["x1"], assignment["x2"], assignment["z"])
        if rng.random() < task.noise:
            y = 1 - y
        rows.append(Row(assignment["x1"], assignment["x2"], y, assignment["z"]))
    return {"rows": rows, "applied": applied, "cost": task.costs[variable]}


def survivors(rows, candidates=None) -> list[str]:
    candidates = list(candidates or openworld85.DETERMINISTIC)
    scored = {h: openworld85.accuracy(h, rows) for h in openworld85.DETERMINISTIC}
    best = max(scored.values())
    tol = max(0.04, 2.0 * math.sqrt(0.25 / max(len(rows), 2)))
    return sorted(h for h in candidates if scored[h] >= best - tol)


def decisive(rows) -> bool:
    """Is a lone survivor actually settled, or is it just the best of a bad set?

    A deterministic hypothesis that explains the observations at 0.69 while its nearest rival sits
    at 0.58 is not a conclusion, it is the least wrong member of a wrong space. Requiring a high
    fit and a real gap is what makes "stop, we already know" different from "stop, we gave up".
    """
    scored = sorted((openworld85.accuracy(h, rows) for h in openworld85.DETERMINISTIC),
                    reverse=True)
    return scored[0] >= 0.90 and scored[0] - scored[1] >= 0.10


def verification_action(task: Task, candidate: str) -> tuple | None:
    """Which experiment would test this lone candidate at all: the variable it names, if movable."""
    named = {"x1": "x1", "x2": "x2", "z": "z"}.get(candidate)
    order = ([named] if named in task.interventable else []) + list(task.interventable)
    for variable in order:
        return (variable, 1)
    return None


def actions(task: Task) -> list[tuple]:
    return [(v, val) for v in task.interventable for val in (0, 1)]


def reachable_cells(task: Task) -> tuple:
    """Cells the design can actually reach: frozen variables never move, not even under do()."""
    return tuple(c for c in [(x1, x2, z) for x1, x2 in ALL_CELLS for z in (0, 1)]
                 if not (("x1" in task.frozen and c[0] != 0) or ("x2" in task.frozen and c[1] != 0)))


def _profile(name: str, variable: str, value: int, cells, frozen=()) -> tuple:
    """What this hypothesis predicts over the reachable cells, with the treatment fixed."""
    fn = openworld85.DETERMINISTIC[name]
    out = []
    for x1, x2, z in cells:
        assignment = {"x1": x1, "x2": x2, "z": z}
        if variable not in frozen:
            assignment[variable] = value
        out.append(fn(assignment["x1"], assignment["x2"], assignment["z"]))
    return tuple(out)


def information_gain(candidates, variable, value, cells=None, frozen=()) -> float:
    if len(candidates) <= 1:
        return 0.0
    cells = cells or tuple((x1, x2, z) for x1, x2 in ALL_CELLS for z in (0, 1))
    groups: dict[tuple, int] = {}
    for h in candidates:
        key = _profile(h, variable, value, cells, frozen)
        groups[key] = groups.get(key, 0) + 1
    total = len(candidates)
    return math.log2(total) - sum(c * math.log2(c) for c in groups.values()) / total


def disagreement(candidates, variable, value, cells=None, frozen=()) -> float:
    cells = cells or tuple((x1, x2, z) for x1, x2 in ALL_CELLS for z in (0, 1))
    profiles = [_profile(h, variable, value, cells, frozen) for h in candidates]
    if len(profiles) <= 1:
        return 0.0
    spread = 0.0
    for i in range(len(profiles[0])):
        col = [p[i] for p in profiles]
        ones = sum(col) / len(col)
        if 0.0 < ones < 1.0:
            spread += -(ones * math.log2(ones) + (1 - ones) * math.log2(1 - ones))
    return spread


def _choose(arm, task, candidates, step, rng, budget_left):
    options = [a for a in actions(task) if task.costs[a[0]] <= budget_left]
    cells, frozen = reachable_cells(task), task.frozen
    if not options:
        return None
    if arm == "A":
        return rng.choice(options)
    if arm == "B":
        order = [("x1", 0), ("x1", 1), ("x2", 0), ("x2", 1), ("z", 0), ("z", 1)]
        feasible = [a for a in order if a in options]
        return feasible[step % len(feasible)]
    if arm == "C":
        return max(options, key=lambda a: (disagreement(candidates, *a, cells, frozen),
                                          -task.costs[a[0]]))
    if arm == "D":
        return max(options, key=lambda a: (information_gain(candidates, *a, cells, frozen),
                                          -task.costs[a[0]]))
    return max(options, key=lambda a: (information_gain(candidates, *a, cells, frozen)
                                       / task.costs[a[0]], -task.costs[a[0]]))


def run_task(task_name: str, arm: str, seed: int) -> dict:
    task = TASKS[task_name]
    rng = random.Random(6100 + seed + ord(arm) + len(task_name))
    ledger = budget85.CostLedger()
    audit = audit85.AuditLedger(task.audit, task.audit_loss, seed)
    observation = observe(task, seed)
    ledger.charge_computation(len(openworld85.DETERMINISTIC), 1)
    candidates = survivors(observation)
    trace = [{"step": 0, "kind": "observe", "survivors": list(candidates)}]
    states: list[str] = []
    expansion = None
    step = 0
    stopped_reason = ""

    challenged = False
    certified = False
    while True:
        # a single, purely observational explanation that is one observed variable is what an
        # effect looks like; challenge it once before calling the case closed
        if arm == "F" and candidates == ["z"] and not challenged:
            challenged = True
            budget_left = task.budget - ledger.total
            if task.costs["z"] <= budget_left:
                result = run_do(task, "z", 1, seed + 77)
                action_id = f"{task_name}:{seed}:challenge:z=1"
                audit.record(action_id, "z", 1, result["applied"])
                ledger.charge_experiment(result["cost"])
                state = audit85.classify(audit.lookup(action_id), True)
                candidates = survivors(result["rows"])
                certified = True
                trace.append({"step": step, "kind": "challenge", "action": ["z", 1],
                              "state": state, "survivors": list(candidates)})
                continue
        if len(candidates) == 1:
            if arm != "F" or certified or decisive(observation):
                stopped_reason = "resolved"
                break
            # a lone candidate that explains only 69% of the observations is a suspect, not an
            # answer: test it before believing it
            action = verification_action(task, candidates[0])
            if action is None or task.costs[action[0]] > task.budget - ledger.total:
                stopped_reason = "untestable"
                break
            result = run_do(task, action[0], action[1], seed + 41)
            action_id = f"{task_name}:{seed}:test:{action[0]}={action[1]}"
            audit.record(action_id, action[0], action[1], result["applied"])
            ledger.charge_experiment(result["cost"])
            step += 1
            state = audit85.classify(audit.lookup(action_id), False)
            verdict = openworld85.assess(candidates, observation, result["rows"])
            trace.append({"step": step, "kind": "test_lone_candidate", "action": list(action),
                          "state": state, "space_state": verdict["state"]})
            if verdict["state"] == openworld85.MODEL_INCOMPLETE:
                ledger.charge_verification(1)
                model = openworld85.fit_latent(observation + result["rows"])
                fresh = run_do(task, "x1", 1, seed + 901)
                ledger.charge_experiment(fresh["cost"], retry=True)
                check = openworld85.verify_expansion(model, fresh["rows"],
                                                     list(openworld85.DETERMINISTIC))
                ledger.charge_verification(1)
                ledger.charge_revision(3)
                expansion = {"verdict": verdict, "model": model.as_dict(),
                             "verification": check}
                trace.append({"step": step, "kind": "expand_space", "survivors": [],
                              "accepted": check["accepted"]})
                candidates = []
                stopped_reason = "space_expanded" if check["accepted"] else "expansion_rejected"
                break
            candidates = survivors(result["rows"], candidates)
            certified = True
            continue
        if not candidates:
            stopped_reason = "empty"
            break
        budget_left = task.budget - ledger.total
        options = [a for a in actions(task) if task.costs[a[0]] <= budget_left]
        if not options:
            stopped_reason = "budget"
            break
        if arm == "F":
            cells, frozen = reachable_cells(task), task.frozen
            gains = [(a, information_gain(candidates, *a, cells, frozen)) for a in options]
            best_action, best_ig = max(gains, key=lambda kv: kv[1])
            worth = best_ig * VALUE_OF_RESOLUTION > task.costs[best_action[0]]
            if not worth:
                stopped_reason = "not_worth_it"
                trace.append({"step": step, "kind": "stop_rule",
                              "expected_gain": round(best_ig * VALUE_OF_RESOLUTION, 3),
                              "cost": task.costs[best_action[0]],
                              "note": "expected resolution is worth less than the experiment"})
                break
            action = _choose("E", task, candidates, step, rng, budget_left)
        else:
            action = _choose(arm, task, candidates, step, rng, budget_left)
        if action is None:
            stopped_reason = "budget"
            break

        result = run_do(task, action[0], action[1], seed + step)
        action_id = f"{task_name}:{seed}:{step}:{action[0]}={action[1]}"
        audit.record(action_id, action[0], action[1], result["applied"])
        ledger.charge_experiment(result["cost"])
        step += 1

        record = audit.lookup(action_id)
        new_candidates = [h for h in candidates if h in survivors(result["rows"], candidates)]
        shrank = set(new_candidates) != set(candidates)
        state = audit85.classify(record, shrank)
        states.append(state)

        if arm == "F":
            verdict = openworld85.assess(candidates, observation, result["rows"])
            if state == audit85.EXECUTION_UNKNOWN:
                trace.append({"step": step, "kind": "unknown_execution", "action": list(action),
                              "note": "no record certifies this action; rows are not used as "
                                      "interventional evidence"})
                stopped_reason = "unverifiable"
                break
            if state == audit85.EXECUTION_FAILED:
                retry = run_do(task, action[0], action[1], seed + step + 500)
                retry_id = action_id + ":retry"
                audit.record(retry_id, action[0], action[1], retry["applied"])
                ledger.charge_experiment(retry["cost"], retry=True)
                rrec = audit.lookup(retry_id)
                if rrec is None or not rrec.applied:
                    trace.append({"step": step, "kind": "retry_unverified", "action": list(action)})
                    stopped_reason = "unverifiable"
                    break
                retry_candidates = [h for h in candidates
                                    if h in survivors(retry["rows"], candidates)]
                trace.append({"step": step, "kind": "retry", "action": list(action),
                              "survivors": list(retry_candidates)})
                candidates = retry_candidates
                continue
            if verdict["state"] == openworld85.MODEL_INCOMPLETE:
                ledger.charge_verification(1)
                model = openworld85.fit_latent(observation + result["rows"])
                fresh = run_do(task, "x1", 1, seed + 900)
                ledger.charge_experiment(fresh["cost"], retry=True)
                check = openworld85.verify_expansion(model, fresh["rows"], candidates)
                ledger.charge_verification(1)
                ledger.charge_revision(3)
                expansion = {"verdict": verdict, "model": model.as_dict(),
                             "verification": check}
                trace.append({"step": step, "kind": "expand_space", "action": list(action),
                              "state": verdict["state"], "accepted": check["accepted"]})
                if check["accepted"]:
                    candidates = []
                    stopped_reason = "space_expanded"
                else:
                    stopped_reason = "expansion_rejected"
                break
            if not audit85.may_update(state):
                trace.append({"step": step, "kind": "uninformative", "action": list(action),
                              "state": state})
                candidates = candidates
                continue

        candidates = new_candidates
        certified = state == audit85.EXECUTED_INFORMATIVE
        trace.append({"step": step, "kind": "experiment", "action": list(action),
                      "state": state, "survivors": list(candidates)})

    # outcome
    if stopped_reason == "space_expanded":
        outcome = "correct" if task.kind == "confounded" else "abstain"
        claim = "latent(U->x1, U->y)"
    elif len(candidates) == 1:
        claim = candidates[0]
        outcome = "correct" if claim == task.truth else "wrong"
    elif not candidates:
        claim = None
        outcome = "abstain" if arm == "F" else "wrong"
    else:
        claim = None
        outcome = "abstain" if arm == "F" else "wrong"

    exhausted = stopped_reason == "budget" and len(candidates) != 1
    return {"task": task_name, "arm": arm, "seed": seed, "outcome": outcome, "claim": claim,
            "truth": task.truth, "stopped_reason": stopped_reason,
            "survivors": list(candidates), "cost": ledger.as_dict(),
            "budget_exhausted": exhausted, "execution_states": states,
            "expansion": expansion, "audit_records": audit.issued(), "trace": trace}