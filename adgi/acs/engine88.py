"""alpha.88: the state that had never been reached, and the cost of reaching it honestly.

alpha.87 shipped five states and its own report admitted that one of them, ``MODEL_INCOMPLETE``, had
never been produced by a task: the pre-registration said a k-class latent family can mimic almost
any eight-cell table, so no truth could be relied on to fall outside the grammar.

That admission is half right and half wrong, and both halves matter. It is right that a 3-class
latent family is nearly saturated on an eight-cell table. It is wrong that no table escapes the
grammar: a parity truth with *unequal* margins -- ``y = 1[x1 == x2]`` where ``x1`` and ``x2`` are
independent with different base rates -- is rejected by every family in the grammar, at every seed,
because each family either fixes balanced margins or forces x1 and x2 to be dependent.

So the task exists after all. It is added here with its expected state declared before the run, and
a second, more extreme version of the same truth is added so that the result cannot be a one-off.
The diagnostics next to it exist because the obvious objection is "your EM simply failed to fit":
the report therefore carries the gap between the best structure's log-likelihood and the saturated
model's, and the worst per-cell deviation, for both tables.
"""
from __future__ import annotations

import hashlib
import json
import math

from . import engine87, infer87, infer88, pipeline88, space87 as sp, verify87, verify88

MISS_TASKS = {
    "G_parity_margins": {"px": 0.85, "pb": 0.15, "flip": 0.10,
                         "note": "y = 1[x1 == x2] with independent, unequal margins"},
    "H_parity_extreme": {"px": 0.90, "pb": 0.10, "flip": 0.05,
                         "note": "the same parity, further from balanced and less noisy"},
}
MISS_SEEDS = (101, 202, 303, 404, 505, 606, 707, 808)


def parity_cells(px: float, pb: float, flip: float) -> dict:
    """y = 1[x1 == x2] with independent margins and a symmetric flip rate."""
    out = {}
    for a in (0, 1):
        for b in (0, 1):
            p1 = (1 - flip) if a == b else flip
            pa = px if a else 1 - px
            pbb = pb if b else 1 - pb
            for y in (0, 1):
                out[(a, b, y)] = pa * pbb * (p1 if y else 1 - p1)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def _saturated_loglik(counts: dict, n: int) -> float:
    total = 0.0
    for cell, c in counts.items():
        if c:
            total += c * math.log(c / n)
    return total


def run_misspecified(name: str, seed: int) -> dict:
    spec = MISS_TASKS[name]
    cells = parity_cells(spec["px"], spec["pb"], spec["flip"])
    rows = verify87.sample_cells(cells, 600, name, seed)
    verdict = infer88.infer(rows, {}, wide=True)
    structures = sp.grammar(rows, wide=True)
    counts = sp._counts(rows)
    n = len(rows)
    scored = []
    for s in structures:
        t = infer87.table_test(s, counts)
        scored.append({"structure": s.key(), "p": t["p"], "worst_cell_z": t["worst_cell_z"],
                       "n_params": s.n_params, "df": t["df"], "loglik": s.fit_loglik})
    best = max(scored, key=lambda x: x["p"])
    sat = _saturated_loglik(counts, n)
    return {"task": name, "seed": seed, "state": verdict.state,
            "expected_state": infer87.MODEL_INCOMPLETE,
            "correct": verdict.state == infer87.MODEL_INCOMPLETE,
            "admissible": len(verdict.admissible),
            "best_fit": best,
            "loglik_gap_to_saturated": round(sat - best["loglik"], 3),
            "families_tried": len(structures),
            "note": spec["note"]}


def misspec_matrix(seeds=MISS_SEEDS) -> dict:
    out = {}
    for name in MISS_TASKS:
        runs = [run_misspecified(name, s) for s in seeds]
        states = [r["state"] for r in runs]
        out[name] = {
            "expected": infer87.MODEL_INCOMPLETE,
            "states": states,
            "state_agreement": {s: states.count(s) / len(states) for s in sorted(set(states))},
            "correct_rate": sum(1 for r in runs if r["correct"]) / len(runs),
            "admissible_max": max(r["admissible"] for r in runs),
            "best_p_max": max(r["best_fit"]["p"] for r in runs),
            "best_worst_cell_z_min": min(r["best_fit"]["worst_cell_z"] for r in runs),
            "loglik_gap_min": min(r["loglik_gap_to_saturated"] for r in runs),
            "families_tried": runs[0]["families_tried"],
        }
    return out


def pipeline_matrix(seeds=None) -> dict:
    """The closed loop, task by task, seed by seed."""
    return pipeline88.state_matrix(seeds or pipeline88.SEEDS)


def closed_loop_digest(seeds=None) -> str:
    """A digest over the whole closed loop: every task, every seed, every decision."""
    matrix = pipeline_matrix(seeds)
    body = {name: {"expected": row["expected"],
                   "states": row["states"]} for name, row in matrix.items()}
    # the per-seed detail matters: a digest over final states alone would miss a seed where the
    # right state was reached for the wrong reason
    detail = {name: {seed: pipeline88.run_task(name, seed)["state"]
                     for seed in (seeds or pipeline88.SEEDS)} for name in pipeline88.TASKS}
    payload = {"matrix": body, "detail": detail,
               "blocked": {name: {seed: sorted(sum((v["blockers"] for v in
                                                    pipeline88.run_task(name, seed)["measurements_blocked"].values()), []))
                                  for seed in (seeds or pipeline88.SEEDS)}
                           for name in ("D_broken_executor", "J_placebo_moves",
                                        "L_placebo_underpowered")}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def states_reached(report: dict) -> dict:
    """Every state the machine can emit, and where it is emitted from."""
    reached = {}
    for name, row in report["states"].items():
        for s in row["states"]:
            reached.setdefault(s, []).append(name)
    for name, row in report["misspecified"].items():
        for s in row["states"]:
            reached.setdefault(s, []).append(name)
    for name, row in report.get("pipeline", {}).items():
        for s in row["states"]:
            reached.setdefault(s, []).append(name)
    return {s: sorted(set(v)) for s, v in reached.items()}


def run(seeds=(101, 202, 303, 404, 505, 606, 707, 808)) -> dict:
    report = engine87.run(seeds=seeds)
    truth_cells = {c: engine87._lc_mediator_cells()[i] for i, c in enumerate(sp.CELLS)}
    report["misspecified"] = misspec_matrix()
    report["pipeline"] = pipeline_matrix()
    report["pipeline_seed101"] = {n: pipeline88.run_task(n, 101) for n in pipeline88.TASKS}
    report["states_reached"] = states_reached(report)
    report["power_reference_aware"] = verify88.power_study_reference_aware(truth_cells, n=600,
                                                                           n_ref=600)
    report["reference_sensitivity"] = verify88.reference_sensitivity(truth_cells, n=600)
    return report