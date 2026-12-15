"""Five questions about alpha.86, answered with experiments rather than prose.

Nothing here changes a version. It measures what the shipped pipeline does when the world is not
the world it was written for:

  Q1 rival structures that produce the same observational data
  Q2 what the gap test assumes about the do() batch that the evidence chain does not certify
  Q3 the full denominator behind "15 of 15 accepted"
  Q4 the task, not the seed, as the unit of inference
  Q5 structures outside the binary latent-class form

Run: python3 scripts/probe_alpha86_identifiability.py
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import discover86, engine86  # noqa: E402
from adgi.acs.discover86 import chi2_sf  # noqa: E402

Row = engine86.Row


def stable_seed(*parts) -> int:
    """A seed that does not move between processes.

    ``hash()`` on strings is salted per interpreter, so the earlier version of this probe produced
    different data in every new process. Every draw below is now derived from a digest.
    """
    body = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(body).digest()[:8], "big")

SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]


# --------------------------------------------------------------------------------------------------
# mechanisms: each returns observational rows; each has its own intervention semantics
# --------------------------------------------------------------------------------------------------
def _bernoulli(rng, p):
    return 1 if rng.random() < p else 0


def mechanism(name, n=600, seed=101, flip=0.02, **kw):
    """Generate observational rows under one of several structures sharing the same columns."""
    rng = random.Random(stable_seed("obs", name, seed, kw.get("phase", 0)))
    rows = []
    for i in range(n):
        u = _bernoulli(rng, 0.5)
        if name == "common_cause":                  # U -> x1, U -> x2, x2 -> y
            x1 = u if rng.random() < 0.85 else 1 - u
            x2 = u if rng.random() < 0.85 else 1 - u
            y = x2 if rng.random() > flip else 1 - x2
        elif name == "confounded_direct":            # U -> x1, U -> y (the alpha.86 shape)
            x1 = u if rng.random() < 0.85 else 1 - u
            y = u if rng.random() < 0.70 else 1 - u
            x2 = _bernoulli(rng, 0.5)
        elif name == "proxy_copy":                  # identical joint law, different do() semantics
            x1 = u if rng.random() < 0.85 else 1 - u
            x2 = u if rng.random() < 0.85 else 1 - u
            y = x2
        elif name == "direct_and_mediated":         # a direct path that shifts the mean
            x1 = u if rng.random() < 0.85 else 1 - u
            x2 = u if rng.random() < 0.85 else 1 - u
            y = x2 if rng.random() > 0.02 else 1 - x2
            if x1 == 1 and rng.random() < 0.35:
                y = 1
        elif name == "direct_xor_blind":             # a direct path the mean cannot see
            x1 = u if rng.random() < 0.85 else 1 - u
            x2 = u if rng.random() < 0.85 else 1 - u
            y = x2 if rng.random() > 0.02 else 1 - x2
            if x1 == 1 and rng.random() < 0.30:
                y = 1 - y
        elif name == "chain":                        # x1 -> x2 -> y, nothing latent
            x1 = _bernoulli(rng, 0.5)
            x2 = x1 if rng.random() < 0.85 else 1 - x1
            y = x2 if rng.random() < 0.85 else 1 - x2
        elif name == "three_class":                  # U has three levels
            u = rng.choice([0, 1, 2])
            x1 = u if rng.random() < 0.85 else rng.choice([0, 1, 2])
            x2 = 1 if u == 2 else (0 if u == 0 else _bernoulli(rng, 0.5))
            y = x2 if rng.random() > 0.02 else 1 - x2
        elif name == "continuous_latent":            # U is continuous, effects are linear
            u = rng.gauss(0, 1)
            x1 = int(u > 0.3)
            x2 = int(u > -0.3)
            y = int(0.9 * u + rng.gauss(0, 0.4) > 0)
        elif name == "two_latents":                  # two independent latent factors
            u1, u2 = _bernoulli(rng, 0.5), _bernoulli(rng, 0.5)
            x1 = u1 if rng.random() < 0.9 else 1 - u1
            x2 = u2 if rng.random() < 0.9 else 1 - u2
            y = 1 if (u1 + u2 >= 1) else 0
        elif name == "threshold_nonlinear":          # y = 1[x1 + x2 + U >= 2]
            u = _bernoulli(rng, 0.5)
            x1 = u if rng.random() < 0.85 else 1 - u
            x2 = u if rng.random() < 0.85 else 1 - u
            y = 1 if (x1 + x2 + u >= 2) else 0
        elif name == "phase_shift":                   # the mechanism changes halfway through
            early = i < n // 2
            if early:
                x1 = u if rng.random() < 0.85 else 1 - u
                x2 = u if rng.random() < 0.85 else 1 - u
                y = x2
            else:
                x1 = _bernoulli(rng, 0.5)
                x2 = _bernoulli(rng, 0.5)
                y = x1 ^ x2
        else:
            raise ValueError(name)
        rows.append(Row(x1, x2, y, _bernoulli(rng, 0.5)))
    return rows


def do_batches(name, seed, n=200, exogenous=True, drift=False):
    """The same interventions under three different execution regimes.

    Every draw is seeded from a digest so the batches are identical in any process.
    """
    out = {}
    for variable in ("x1", "x2"):
        pair = {}
        for value in (0, 1):
            rng = random.Random(stable_seed("do", name, seed, variable, value))
            rows = []
            for i in range(n):
                if drift:
                    u = value if rng.random() < 0.75 else 1 - value
                elif exogenous:
                    u = _bernoulli(rng, 0.5)
                else:
                    # the executor moves the treatment and the hidden state together
                    u = value if rng.random() < 0.95 else 1 - value
                u1, u2 = u, _bernoulli(rng, 0.5)
                x1 = value if variable == "x1" else _bernoulli(rng, 0.5)
                x2 = value if variable == "x2" else _bernoulli(rng, 0.5)
                if name in ("common_cause", "proxy_copy", "direct_and_mediated",
                            "direct_xor_blind", "three_class", "threshold_nonlinear"):
                    # U -> x1 and U -> x2 stay in place; do() only breaks the arrow into the target
                    if variable != "x1":
                        x1 = u if rng.random() < 0.85 else 1 - u
                    if variable != "x2":
                        x2 = u if rng.random() < 0.85 else 1 - u
                    if name == "proxy_copy":
                        y = x2 if variable != "x2" else (u if rng.random() < 0.85 else 1 - u)
                    elif name == "direct_and_mediated":
                        y = x2 if rng.random() > 0.02 else 1 - x2
                        if x1 == 1 and rng.random() < 0.35:
                            y = 1
                    elif name == "direct_xor_blind":
                        y = x2 if rng.random() > 0.02 else 1 - x2
                        if x1 == 1 and rng.random() < 0.30:
                            y = 1 - y
                    elif name == "three_class":
                        y = x2 if rng.random() > 0.02 else 1 - x2
                    elif name == "threshold_nonlinear":
                        y = 1 if (x1 + x2 + u >= 2) else 0
                    else:
                        y = x2 if rng.random() > 0.02 else 1 - x2
                elif name == "confounded_direct":
                    if variable != "x1":
                        x1 = u if rng.random() < 0.85 else 1 - u
                    y = u if rng.random() < 0.70 else 1 - u
                elif name == "chain":
                    if variable != "x1":
                        x1 = _bernoulli(rng, 0.5)
                    x2 = value if variable == "x2" else (
                        x1 if rng.random() < 0.85 else 1 - x1)
                    y = x2 if rng.random() < 0.85 else 1 - x2
                elif name == "continuous_latent":
                    uu = rng.gauss(0, 1)
                    if variable != "x1":
                        x1 = int(uu > 0.3)
                    if variable != "x2":
                        x2 = int(uu > -0.3)
                    y = int(0.9 * uu + rng.gauss(0, 0.4) > 0)
                elif name == "two_latents":
                    # U1 drives x1 and y; U2 drives x2 and y; an intervention on x1 removes the
                    # arrow U1 -> x1 but leaves U1 -> y intact
                    v = rng.random() < 0.9
                    if variable == "x1":
                        x1 = value
                        u1_eff = v
                    else:
                        x1 = u1 if (u1 := _bernoulli(rng, 0.5)) else (1 - u1)
                        u1_eff = x1
                    if variable == "x2":
                        x2 = value
                        u2_eff = rng.random() < 0.9
                    else:
                        u2 = _bernoulli(rng, 0.5)
                        x2 = u2 if rng.random() < 0.9 else 1 - u2
                        u2_eff = x2
                    y = 1 if (u1_eff + u2_eff >= 1) else 0
                elif name == "phase_shift":
                    early = i < n // 2
                    if early:
                        if variable != "x1":
                            x1 = u if rng.random() < 0.85 else 1 - u
                        if variable != "x2":
                            x2 = u if rng.random() < 0.85 else 1 - u
                        y = x2
                    else:
                        if variable != "x1":
                            x1 = _bernoulli(rng, 0.5)
                        if variable != "x2":
                            x2 = x1 if rng.random() < 0.85 else 1 - x1
                        y = x1 ^ x2
                else:
                    raise ValueError(name)
                rows.append(Row(x1, x2, y, _bernoulli(rng, 0.5)))
            pair[str(value)] = rows
        out[variable] = pair
    return out


# --------------------------------------------------------------------------------------------------
# Q1: rival structures
# --------------------------------------------------------------------------------------------------
def q1_rivals():
    answer = {}
    for name in ("common_cause", "proxy_copy", "direct_and_mediated", "chain"):
        obs = mechanism(name, seed=101)
        out = discover86.discover(obs, do_batches(name, 101), ("x1", "x2"))
        answer[name] = {"status": out["status"],
                        "parents": (out["proposal"] or {}).get("parents"),
                        "classes": (out["proposal"] or {}).get("classes"),
                        "reason": out["reason"],
                        "gap": {k: v.get("discrepancy_z") for k, v in
                                (out["derivation"][0]["detail"] or {}).items()}}
    # do two mechanisms with the same joint law look the same to the pipeline?
    a = mechanism("common_cause", seed=101, flip=0.0, n=20000)
    b = mechanism("proxy_copy", seed=101, n=20000)
    same = _joint_table_gap(a, b)
    statuses = sorted({v["status"] for v in answer.values()})
    return {"per_mechanism": answer,
            "identical_law_check": same,
            "distinct_statuses_used": statuses,
            "has_underdetermined_state": "underdetermined" in statuses,
            "note": "proxy_copy and common_cause share the same joint law up to the noise flip; "
                    "the pipeline separates them only because do(x2) behaves differently, and it "
                    "reports no state meaning 'several structures survive'"}


def _joint_table_gap(rows_a, rows_b):
    from collections import Counter
    ca = Counter((r.x1, r.x2, r.y) for r in rows_a)
    cb = Counter((r.x1, r.x2, r.y) for r in rows_b)
    na, nb = len(rows_a), len(rows_b)
    worst = 0.0
    detail = {}
    for key in set(ca) | set(cb):
        d = abs(ca[key] / na - cb[key] / nb)
        detail[str(key)] = round(d, 4)
        worst = max(worst, d)
    return {"max_cell_difference": round(worst, 4), "per_cell": detail,
            "same_joint_law_at_this_sample": bool(worst < 0.03)}


# --------------------------------------------------------------------------------------------------
# Q2: what the gap test assumes about the batch
# --------------------------------------------------------------------------------------------------
def q2_exogeneity():
    """The gap test compares p(y|x) with p(y|do(x)). That comparison is only meaningful if the
    do() batch is exogenous: the treatment moves, the hidden state does not follow it."""
    out = {}
    for regime, kwargs in (("genuine_randomised", {}),
                           ("batch_moves_the_hidden_state", {"exogenous": False}),
                           ("environment_drift_with_the_request", {"drift": True})):
        obs = mechanism("confounded_direct", seed=101)
        batches = do_batches("confounded_direct", 101, **kwargs)
        gaps = discover86.gap(obs, batches)
        res = discover86.discover(obs, batches, ("x1", "x2"))
        out[regime] = {"x1": {k: gaps["x1"].get(k) for k in
                              ("observational", "interventional", "discrepancy_z", "confounded")},
                       "status": res["status"],
                       "claimed_parents": (res["proposal"] or {}).get("parents"),
                       "truth": "U -> x1, U -> y, so a hidden cause does exist"}
    out["null_intervention_arm"] = {
        "what": "no randomised null arm exists; the closest control is the decoy task, where z is "
                "an effect of y rather than a randomised inactive variable",
        "status": "absent"}
    return out


# --------------------------------------------------------------------------------------------------
# Q3: the denominator behind 15 of 15
# --------------------------------------------------------------------------------------------------
def q3_funnel():
    from adgi.acs import gates86
    rows = gates86.run_matrix()["rows"]
    funnel = {}
    for arm in engine86.ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        statuses = {}
        for r in subset:
            st = (r["detail"].get("discovery") or {}).get("status") or r["status"]
            statuses[st] = statuses.get(st, 0) + 1
        verified = sum(1 for r in subset if r["detail"].get("verification"))
        accepted = sum(1 for r in subset
                       if (r["detail"].get("verification") or {}).get("accepted"))
        funnel[arm] = {"episodes": len(subset), "statuses": statuses,
                       "reached_verification": verified, "accepted": accepted,
                       "rejected_at_verification": verified - accepted}

    # power of the verifier against two wrong constructions: one the mean can see, one it cannot
    detail = []
    for seed in SEEDS:
        obs = mechanism("direct_and_mediated", seed=seed)
        out = discover86.discover(obs, do_batches("direct_and_mediated", seed), ("x1", "x2"))
        if out["status"] != "proposed":
            detail.append({"seed": seed, "stopped_at": out["status"]})
            continue
        fresh = do_batches("direct_and_mediated", seed + 900)
        v = discover86.verify(out["proposal"], fresh["x1"]["0"], fresh["x1"]["1"])
        detail.append({"seed": seed, "claimed_parents": out["proposal"]["parents"],
                       "predicted_do_effect": 0.0, "observed_do_effect": v.get("do_effect"),
                       "z": v.get("z"), "accepted": v.get("accepted")})
    blind = []
    for seed in SEEDS:
        obs = mechanism("direct_xor_blind", seed=seed)
        out = discover86.discover(obs, do_batches("direct_xor_blind", seed), ("x1", "x2"))
        if out["status"] != "proposed":
            blind.append({"seed": seed, "stopped_at": out["status"]})
            continue
        fresh = do_batches("direct_xor_blind", seed + 900)
        v = discover86.verify(out["proposal"], fresh["x1"]["0"], fresh["x1"]["1"])
        blind.append({"seed": seed, "claimed_parents": out["proposal"]["parents"],
                      "observed_do_effect": v.get("observed_do_effect"), "z": v.get("z"),
                      "accepted": v.get("accepted")})
    return {"funnel": funnel,
            "verifier_power_against_a_mean_shifting_direct_path": {
                "attempts": len(detail),
                "accepted_although_wrong": sum(1 for d in detail if d.get("accepted")),
                "detail": detail},
            "verifier_power_against_a_symmetric_direct_path": {
                "attempts": len(blind),
                "accepted_although_wrong": sum(1 for d in blind if d.get("accepted")),
                "detail": blind},
            "note": "the 15-of-15 figure is 15 acceptances out of 16 candidate constructions; one "
                    "stopped at the cardinality test and never reached verification, so the "
                    "verifier has never been observed to reject anything"}


# --------------------------------------------------------------------------------------------------
# Q4: the task as the unit of inference
# --------------------------------------------------------------------------------------------------
def q4_task_level():
    from adgi.acs import gates86
    rows = gates86.run_matrix()["rows"]
    tasks = list(engine86.TASKS)
    per_task = {}
    for task in tasks:
        diffs = []
        for seed in gates86.PREREGISTRATION["seeds"]:
            sub = [r for r in rows if r["seed"] == seed and r["task"] == task]
            diffs.append(gates86.utility([r for r in sub if r["arm"] == "F86"])
                         - gates86.utility([r for r in sub if r["arm"] == "A85"]))
        per_task[task] = {"mean_gap": round(statistics.fmean(diffs), 4),
                          "sd": round(statistics.stdev(diffs), 4) if len(diffs) > 1 else 0.0,
                          "positive_in": sum(1 for d in diffs if d > 0)}

    task_means = [per_task[t]["mean_gap"] for t in tasks]
    m = statistics.fmean(task_means)
    sd = statistics.stdev(task_means)
    se = sd / math.sqrt(len(task_means))
    z = 1.959963985
    loo = {t: round(statistics.fmean([per_task[u]["mean_gap"] for u in tasks if u != t]), 4)
           for t in tasks}

    rng = random.Random(86)
    boot = []
    for _ in range(4000):
        draw = [task_means[rng.randrange(len(task_means))] for _ in task_means]
        boot.append(statistics.fmean(draw))
    boot.sort()
    return {"per_task": per_task,
            "task_level_mean": round(m, 4),
            "task_level_ci95": [round(m - z * se, 4), round(m + z * se, 4)],
            "task_level_se": round(se, 4),
            "leave_one_task_out": loo,
            "cluster_bootstrap_ci95": [round(boot[100], 4), round(boot[-100], 4)],
            "n_task_clusters": len(tasks),
            "note": "with six author-written tasks the interval is wide and its width is set by how "
                    "different the tasks are, not by how many seeds were run"}


# --------------------------------------------------------------------------------------------------
# Q5: outside the binary latent-class form
# --------------------------------------------------------------------------------------------------
def q5_forms():
    out = {}
    for name, truth in (("three_class", "U has three levels, x1 carries them"),
                        ("continuous_latent", "U continuous, linear effects"),
                        ("two_latents", "two independent latent factors"),
                        ("threshold_nonlinear", "y = 1[x1 + x2 + U >= 2]"),
                        ("phase_shift", "the mechanism changes halfway")):
        res = discover86.discover(mechanism(name, seed=101), do_batches(name, 101),
                                  ("x1", "x2"))
        card = next((d for d in res["derivation"] if d["step"].startswith("cardinality")), {})
        out[name] = {"truth": truth, "status": res["status"],
                     "parents": (res["proposal"] or {}).get("parents"),
                     "classes": (res["proposal"] or {}).get("classes"),
                     "cardinality": card.get("detail"), "reason": res["reason"]}
    return {"per_form": out,
            "where_it_blocks": {
                "classes": "fit_latent_class is defined for exactly two latent classes; the "
                           "proposal field is the literal 2, so a three-level cause cannot be "
                           "represented, only approximated",
                "form": "the admitted object is a 2x2 conditional-independence table; a "
                        "continuous or threshold effect is reduced to class marginals",
                "time": "all rows are pooled; nothing in the pipeline indexes time, so a "
                        "mechanism that changes halfway is averaged into one stationary claim",
            }}


def main() -> int:
    result = {"q1": q1_rivals(), "q2": q2_exogeneity(), "q3": q3_funnel(),
              "q4": q4_task_level(), "q5": q5_forms()}
    out = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "probe86.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Q1", json.dumps({k: v["status"] for k, v in result["q1"]["per_mechanism"].items()},
                           ensure_ascii=False))
    print("Q1 has underdetermined state:", result["q1"]["has_underdetermined_state"])
    print("Q2", json.dumps({k: (v.get("status") if isinstance(v, dict) else v)
                            for k, v in result["q2"].items()}, ensure_ascii=False))
    print("Q3 funnel", json.dumps(result["q3"]["funnel"]["F86"], ensure_ascii=False))
    for key in ("verifier_power_against_a_mean_shifting_direct_path",
                "verifier_power_against_a_symmetric_direct_path"):
        print("Q3", key, json.dumps({k: v for k, v in result["q3"][key].items() if k != "detail"},
                                    ensure_ascii=False))
    print("Q4 task-level", result["q4"]["task_level_mean"], result["q4"]["task_level_ci95"],
          "boot", result["q4"]["cluster_bootstrap_ci95"])
    print("Q5", json.dumps({k: (v["status"], v["parents"], v["classes"])
                            for k, v in result["q5"]["per_form"].items()}, ensure_ascii=False))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())