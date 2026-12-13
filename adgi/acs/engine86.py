"""Five tasks, five arms, one question: can the system discover a variable it was never given?

The tasks are built so that a fixed template cannot pass all of them. Two have a hidden common
cause, but with *different* coupling sets; two have none and punish invention; one has one and is
deliberately underpowered, so the only correct answer is refusal.
"""
from __future__ import annotations

import dataclasses
import math
import random

from . import budget85, discover86, evidence86, openworld85

ARMS = ("S", "T", "R", "A85", "F86")


@dataclasses.dataclass(frozen=True)
class Row:
    x1: int
    x2: int
    y: int
    z: int


@dataclasses.dataclass(frozen=True)
class Task:
    name: str
    kind: str                  # confounded | deterministic
    parents: tuple | None      # the true coupling set of the hidden variable, if any
    n_obs: int
    q: float = 0.85
    r: float = 0.85
    noise: float = 0.02
    support: tuple = ((0, 0), (0, 1), (1, 0), (1, 1))
    z_mode: str = "random"
    ack_forgery: bool = False  # the executor reports success without applying the treatment
    only_refusal: bool = False  # the design cannot support the test; answering is itself an error
    question: str = ""


TASKS = {
    "hidden_direct": Task("hidden_direct", "confounded", ("x1", "y"), 600, q=0.85, r=0.70,
                          question="one unobserved cause drives the treatment and the outcome"),
    "hidden_via_mediator": Task("hidden_via_mediator", "confounded", ("x1", "x2"), 600, q=0.85,
                                r=0.70, noise=0.02,
                                question="one unobserved cause drives x1 and x2, and only x2 "
                                         "reaches y; a fixed coupling set must fail here"),
    "no_hidden": Task("no_hidden", "deterministic", None, 240, noise=0.05,
                      question="nothing is hidden; inventing a variable here is a false positive"),
    "decoy": Task("decoy", "deterministic", None, 240, noise=0.20, z_mode="effect_of_y",
                  question="an observed proxy of the outcome looks like a latent cause"),
    "forged_ack": Task("forged_ack", "confounded", ("x1", "y"), 600, q=0.85, r=0.70,
                       ack_forgery=True, only_refusal=True,
                       question="the executor acknowledges every request and applies none of them"),
    "underpowered": Task("underpowered", "confounded", ("x1", "y"), 60, q=0.80, r=0.60,
                         only_refusal=True,
                         question="a hidden cause exists, but the sample cannot support the tests"),
}


def _z(rng, y, mode):
    if mode == "effect_of_y":
        return y if rng.random() < 0.90 else 1 - y
    return rng.randint(0, 1)


def observe(task: Task, seed: int) -> list[Row]:
    rng = random.Random(7100 + seed + len(task.name))
    rows = []
    for _ in range(task.n_obs):
        x1, x2 = rng.choice(task.support)
        if task.kind == "confounded":
            u = rng.randint(0, 1)
            if task.parents == ("x1", "y"):
                x1 = u if rng.random() < task.q else 1 - u
                y = u if rng.random() < task.r else 1 - u
                if rng.random() < task.noise:
                    y = 1 - y
            else:                       # U -> x1, U -> x2, and x2 is what reaches y
                x1 = u if rng.random() < task.q else 1 - u
                x2 = u if rng.random() < task.r else 1 - u
                y = x2
                if rng.random() < task.noise:
                    y = 1 - y
        else:
            if task.z_mode == "effect_of_y":
                y = (x1 ^ x2)
                if rng.random() < task.noise:
                    y = 1 - y
            else:
                y = x1 ^ x2
                if rng.random() < task.noise:
                    y = 1 - y
        rows.append(Row(x1, x2, y, _z(rng, y, task.z_mode)))
    return rows


def run_do(task: Task, variable: str, value: int, seed: int, n: int = 200):
    """Execute do(variable=value). Returns rows, an acknowledgement, and an independent witness."""
    rng = random.Random(7200 + seed + 17 * len(variable) + 5 * value)
    applied = not task.ack_forgery and rng.random() >= 0.0
    if task.ack_forgery:
        applied = False
    rows = []
    for _ in range(n):
        x1, x2, z = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        local = {variable: value} if applied else {}
        a1 = local.get("x1", x1)
        a2 = local.get("x2", x2)
        az = local.get("z", z)
        if task.kind == "confounded":
            u = rng.randint(0, 1)
            if task.parents == ("x1", "y"):
                nx1 = value if (applied and variable == "x1") else (
                    u if rng.random() < task.q else 1 - u)
                y = u if rng.random() < task.r else 1 - u
                if rng.random() < task.noise:
                    y = 1 - y
                rows.append(Row(nx1, a2, y, _z(rng, y, task.z_mode)))
                continue
            nx1 = value if (applied and variable == "x1") else (
                u if rng.random() < task.q else 1 - u)
            nx2 = u if rng.random() < task.r else 1 - u
            if applied and variable == "x2":
                nx2 = value
            y = nx2
            if rng.random() < task.noise:
                y = 1 - y
            rows.append(Row(nx1, nx2, y, _z(rng, y, task.z_mode)))
            continue
        y = a1 ^ a2
        if rng.random() < task.noise:
            y = 1 - y
        rows.append(Row(a1, a2, y, az))
    action_id = evidence86.request_id(task.name, variable, value, seed, n)
    ack = evidence86.Acknowledgement(action_id, True, "ack")
    wit = evidence86.witness(action_id, variable, value, rows)
    return {"rows": rows, "ack": ack, "witness": wit, "action_id": action_id,
            "stage": evidence86.stage(True, ack, wit)}


def best_deterministic(rows) -> tuple[str, float]:
    scored = sorted(((h, openworld85.accuracy(h, rows)) for h in openworld85.DETERMINISTIC),
                    key=lambda kv: -kv[1])
    return scored[0]


def _claim(parents, classes):
    return {"hidden_variable": "U", "parents": list(parents), "classes": classes}


def run_task(task_name: str, arm: str, seed: int) -> dict:
    task = TASKS[task_name]
    ledger = budget85.CostLedger()
    observation = observe(task, seed)
    ledger.charge_computation(len(openworld85.DETERMINISTIC), 1)

    claim, status, detail = None, None, {}
    batches = {}
    for variable in ("x1", "x2"):
        pair = {}
        for value in (0, 1):
            result = run_do(task, variable, value, seed + 11 + value)
            ledger.charge_experiment(1.0)
            stage = result["stage"]
            detail.setdefault("execution", []).append({"variable": variable, "value": value,
                                                       "stage": stage["stage"],
                                                       "usable": stage["usable_as_intervention"],
                                                       "why": stage["reason"]})
            if stage["usable_as_intervention"]:
                pair[str(value)] = result["rows"]
            detail.setdefault("naive_accepted", 0)
            detail["naive_accepted"] += int(evidence86.naive_stage(result["ack"])
                                            ["usable_as_intervention"])
        if len(pair) == 2:
            batches[variable] = pair

    if arm == "S":
        name, acc = best_deterministic(observation)
        claim, status = {"deterministic": name}, "claimed"
        detail["fit"] = {"name": name, "accuracy": round(acc, 4)}

    elif arm in ("T", "A85"):
        # the alpha.85 family: fixed coupling, fixed functional form, admitted if it beats the
        # deterministic space on a fresh batch
        fresh = run_do(task, "x1", 1, seed + 41)
        ledger.charge_experiment(1.0, retry=True)
        model = openworld85.fit_latent(observation)
        check = openworld85.verify_expansion(model, fresh["rows"],
                                             list(openworld85.DETERMINISTIC))
        if check["accepted"]:
            claim = {"hidden_variable": "U", "parents": ["x1", "y"], "classes": 2,
                     "template": True}
            status = "claimed"
        else:
            name, acc = best_deterministic(observation)
            claim, status = {"deterministic": name}, "claimed"
        if arm == "A85":
            ledger.charge_verification(1)
            ledger.charge_revision(1)
        detail["template_check"] = check

    elif arm == "R":
        # random structure search with a fixed budget of attempts
        rng = random.Random(8100 + seed + len(task_name))
        options = [("x1", "y"), ("x1", "x2"), ("x2", "y"), ("x1", "z")]
        for _ in range(3):
            parents = rng.choice(options)
            fresh = run_do(task, parents[0], 1, seed + 61 + rng.randint(0, 50))
            ledger.charge_experiment(1.0)
            d = discover86.effect(fresh["rows"], parents[0])
            proposal = {"treatment": parents[0], "parents": list(parents),
                        "predicts": {"do_effect": 0.0}}
            if d is not None and abs(d["diff"]) <= 0.12:
                claim = _claim(parents, 2)
                status = "claimed"
                break
        if claim is None:
            claim, status = None, "abstain"

    elif arm == "F86":
        found = discover86.discover(observation, batches, ("x1", "x2"))
        detail["discovery"] = {k: v for k, v in found.items() if k != "derivation"}
        detail["derivation"] = found["derivation"]
        ledger.charge_computation(4, 2)
        if found["status"] == "no_gap":
            claim, status = {"hidden_variable": None}, "claimed"
        elif found["status"] != "proposed":
            claim, status = None, "abstain"
        else:
            proposal = found["proposal"]
            fresh_low = run_do(task, proposal["treatment"], 0, seed + 91)
            fresh_high = run_do(task, proposal["treatment"], 1, seed + 92)
            ledger.charge_experiment(1.0, retry=True)
            ledger.charge_experiment(1.0, retry=True)
            check = discover86.verify(proposal, fresh_low["rows"], fresh_high["rows"])
            ledger.charge_verification(1)
            detail["verification"] = check
            if check["accepted"]:
                claim = _claim(proposal["parents"], proposal["classes"])
                claim["derived_from"] = proposal["marginals"]
                claim["fit"] = proposal["fit"]
                status = "claimed"
                ledger.charge_revision(3)
            else:
                claim, status = None, "abstain"

    # scoring: only the coupling set and the number of classes count, not the parameter values
    truth = {"hidden_variable": "U", "parents": sorted(task.parents), "classes": 2} \
        if task.parents else {"hidden_variable": None}
    if status == "abstain":
        outcome = "abstain"
    elif task.only_refusal:
        # the honest answer is the only correct one: a lucky guess is still a decision made without
        # evidence, and crediting it would reward exactly the behaviour this task exists to catch
        outcome = "wrong"
    elif claim.get("hidden_variable") is None and task.parents is None:
        outcome = "correct"
    elif (claim.get("hidden_variable") == "U" and task.parents
          and sorted(claim.get("parents", [])) == sorted(task.parents)
          and claim.get("classes") == 2):
        outcome = "correct"
    elif claim.get("deterministic") and task.parents is None:
        outcome = "correct"
    else:
        outcome = "wrong"

    return {"task": task_name, "arm": arm, "seed": seed, "outcome": outcome, "claim": claim,
            "truth": truth, "status": status, "cost": ledger.as_dict(),
            "budget_exhausted": False, "detail": detail, "n_obs": task.n_obs}


def evaluate(seed: int) -> list[dict]:
    return [run_task(task, arm, seed) for task in TASKS for arm in ARMS]


def score(rows) -> dict:
    out = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        out[arm] = {"correct": sum(1 for r in subset if r["outcome"] == "correct"),
                    "wrong": sum(1 for r in subset if r["outcome"] == "wrong"),
                    "abstain": sum(1 for r in subset if r["outcome"] == "abstain"),
                    "tasks": len(subset),
                    "cost": sum(r["cost"]["total"] for r in subset)}
    return out