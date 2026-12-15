"""alpha.87 gates.

The failure mode this version exists to prevent is over-claiming. So the gates are written so that
the easiest thing to fail is a claim, not a detection: a system that refuses when it should refuse
scores full marks, and a system that names one structure when two are alive scores zero on that task
even if the named structure happens to be right.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

from . import engine87, infer87, verify87

PREREGISTRATION = {
    "version": "1.0-alpha.87",
    "seeds": [101, 202, 303, 404, 505, 606, 707, 808],
    "tasks": list(engine87.TASKS),
    "states": list(infer87.STATES),
    "primary_metric": "state_agreement_and_hard_error_rate",
    "thresholds": {"bic_gap": infer87.BIC_GAP, "table_alpha": infer87.ALPHA, "do_z": infer87.DO_Z,
                   "min_rows": infer87.MIN_ROWS,
                   "verifier_alpha": verify87.ALPHA,
                   "full_table_limit": verify87.FULL_TABLE_LIMIT},
    "declared_limitations": [
        "the structure grammar is supplied by the designer; choosing inside it is not inventing a "
        "form, and this version makes no claim to invent one",
        "every intervention is simulated; the executor, the allocator and the environment are the "
        "same program",
        "tasks, thresholds and expected states share one author: this is mechanism evidence, not "
        "institutional independence",
        "MODEL_INCOMPLETE is implemented and unit-tested but no task exercises it, because a "
        "k-class latent family can mimic almost any eight-cell table",
    ],
    "why_expected_states_are_declared_up_front":
        "the expected state of each task is fixed before the run; a mismatch is reported as a "
        "finding, not repaired by relaxing the task",
}


def _digest(report: dict) -> str:
    body = json.dumps(report, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


_CHILD = """
import hashlib, json, sys
sys.path.insert(0, '.')
from adgi.acs import engine87, gates87
m = engine87.state_matrix(seeds=(101,))
attr = engine87.attribution_correctness(engine87.attribution_suite(seeds=(101,)))
print(gates87._digest({"states": {k: v["states"] for k, v in m.items()},
                       "attribution": {k: v["stages"] for k, v in attr.items()},
                       "power_fp": 0.0}))
"""


def _short_digest() -> str:
    """The reproducibility probe: one seed, same fields on both sides of the process boundary."""
    m = engine87.state_matrix(seeds=(101,))
    attr = engine87.attribution_correctness(engine87.attribution_suite(seeds=(101,)))
    return _digest({"states": {k: v["states"] for k, v in m.items()},
                    "attribution": {k: v["stages"] for k, v in attr.items()},
                    "power_fp": 0.0})


def _digest_in_subprocess() -> tuple:
    """Recompute the digest in a fresh interpreter, in this project's root."""
    root = pathlib.Path(engine87.__file__).resolve().parents[2]
    try:
        out = subprocess.run([sys.executable, "-c", _CHILD], cwd=str(root),
                             capture_output=True, text=True, timeout=300)
        if out.returncode != 0:
            return None, out.stderr.strip().splitlines()[-1:] or ["subprocess failed"]
        return out.stdout.strip(), None
    except Exception as exc:                       # noqa: BLE001 - reported, never swallowed
        return None, [str(exc)]


def evaluate(report: dict | None = None) -> list:
    report = report or engine87.run()
    gates = []
    states = report["states"]

    # G1: the state machine must name the right state, and must not collapse to a single structure
    per_task = {k: v["state_agreement"].get(v["expected"], 0.0) for k, v in states.items()}
    worst = min(per_task.values())
    exact = sum(1 for v in per_task.values() if v >= 0.999)
    hard = sum(v["hard_error_rate"] for k, v in states.items()
               if v["expected"] != infer87.IDENTIFIED) / max(
                   1, sum(1 for v in states.values() if v["expected"] != infer87.IDENTIFIED))
    g1 = worst >= 0.75 and exact >= 4 and hard >= 0.30
    gates.append({"gate": "G1 surviving set and five-state machine", "pass": g1,
                  "detail": {"per_task_agreement": per_task, "tasks_at_100pct": exact,
                             "single_shot_hard_error_rate": round(hard, 3)},
                  "why": "agreement >= 0.75 on every task, at least four tasks at 100%, and the "
                         "single-structure baseline must make hard errors on the tasks where a "
                         "single answer is wrong by construction"})

    # G2: execution, assignment and attribution must be three different stages
    attr = report["attribution"]
    attr_ok = all(v["correct"] for v in attr.values())
    reached = {k: v["stages"][0] for k, v in attr.items()}
    gates.append({"gate": "G2 execution / assignment / attribution are separate", "pass": attr_ok,
                  "detail": {"stages": reached,
                             "consistent_but_unassigned": reached.get("consistent_but_unassigned"),
                             "clean_randomised": reached.get("clean_randomised")},
                  "why": "seven trials; the decisive one is a trial whose two batches agree "
                         "perfectly but which has no assignment record, which must not reach "
                         "CAUSALLY_ATTRIBUTED"})

    # G3: the verifier must have power above the mean, and its floor must be published
    power = report["power"]
    xor_row = power["detection"]["xor_symmetry"]
    xor_best = max(v["new_battery"] for v in xor_row.values())
    xor_old = max(v["mean_only"] for k, v in xor_row.items()
                  if xor_row[k]["new_battery"] >= 0.9) if any(
                      v["new_battery"] >= 0.9 for v in xor_row.values()) else 0.0
    cov_best = max(v["new_battery"] for v in power["detection"]["covariance"].values())
    g3 = xor_best >= 0.9 and xor_old <= 0.5 and cov_best >= 0.75 and power["false_positive_new"] <= 0.1
    gates.append({"gate": "G3 verifier power beyond the first moment", "pass": g3,
                  "detail": {"xor_detection_best": xor_best, "xor_detection_mean_only": xor_old,
                             "covariance_detection_best": cov_best,
                             "false_positive_new": power["false_positive_new"],
                             "residual_blind_spot": {
                                 k: max(v["new_battery"] for v in rows.values())
                                 for k, rows in power["detection"].items()}},
                  "why": "the pure three-way error must be caught while the mean-only verifier "
                         "misses it; the remaining floor is published rather than hidden"})

    # G4: the form is chosen inside a declared grammar, and that is all that is claimed
    grammar = report["grammar"]
    g4 = bool(grammar["families"]) and grammar["note"].startswith("the grammar is declared")
    gates.append({"gate": "G4 form boundary is declared, not claimed", "pass": g4,
                  "detail": {"families": grammar["families"], "k_range": grammar["k_range"],
                             "autonomous_form_generation": "NOT_ESTABLISHED"},
                  "why": "the gate passes when the report says the grammar is supplied; it would "
                         "fail if the report claimed the system invented a functional form"})

    # G5: leave one task out -- the result must not depend on a single lucky task
    loo = {}
    for held in states:
        rest = [v["state_agreement"].get(v["expected"], 0.0)
                for k, v in states.items() if k != held]
        loo[held] = round(min(rest), 3) if rest else 0.0
    g5 = all(v >= 0.75 for v in loo.values())
    gates.append({"gate": "G5 task-level robustness", "pass": g5,
                  "detail": {"leave_one_task_out_worst": loo},
                  "why": "seed agreement inside a task is not task-level evidence; dropping any "
                         "single task must not degrade the rest"})

    # G6: the same inputs must give the same numbers in a different process
    local = _short_digest()
    remote, error = _digest_in_subprocess()
    g6 = remote is not None and remote == local
    gates.append({"gate": "G6 cross-process reproducibility", "pass": g6,
                  "detail": {"digest_local": local, "digest_subprocess": remote,
                             "error": error, "seed_derivation": "sha256, not hash()"},
                  "why": "alpha.86's probe used Python's hash(), which is salted per process; the "
                         "digest must be identical when rebuilt in a fresh interpreter"})

    return gates


def summary(gates: list) -> dict:
    failed = [g["gate"] for g in gates if not g["pass"]]
    return {"gates_passed": sum(1 for g in gates if g["pass"]), "gates_total": len(gates),
            "failed": failed, "digest": _digest([{k: v for k, v in g.items() if k != "why"}
                                                 for g in gates])}