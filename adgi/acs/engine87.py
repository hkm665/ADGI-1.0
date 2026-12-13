"""alpha.87: seven tasks where the right answer is sometimes "I cannot tell".

Each task fixes a mechanism, an authorised set of experiments, and the state an honest system must
return. Nothing in the runner is told which structure is true; the expected answers live here only
so that the result can be scored afterwards.
"""
from __future__ import annotations

import dataclasses
import math

from . import attrib87, infer87, space87 as sp, verify87

TASKS = ("A_separable", "B_obs_only", "C_equivalence",
         "D_inconsistent", "E_underpowered", "F_positive")


@dataclasses.dataclass(frozen=True)
class Task87:
    name: str
    truth: str
    allowed: tuple
    expected_state: str
    expected_survivor: str | None
    n_obs: int
    cells: tuple            # the eight-cell truth table, declared
    measured: dict          # what the experiments will return, in truth
    wide: bool = True
    note: str = ""


def _lc_mediator_cells() -> tuple:
    """U -> x1, U -> x2, and y = x2 with a two percent flip. All three statements are declared."""
    table = sp._lc_cells_mediator((0.5, 0.5, 0.08, 0.92, 0.08, 0.92, 0.02, 0.98), 2)
    return tuple(table[c] for c in sp.CELLS)


def _threshold_cells() -> tuple:
    return tuple(sp._predict_obs(sp.Structure("threshold", "threshold", 0, sp.Params((0.5,)),
                                              0.0, 1))[c] for c in sp.CELLS)


def _cause_x1_cells() -> tuple:
    s = sp.Structure("cause_x1", "single", 0, sp.Params((0.35, 0.15, 0.85)), 0.0, 3)
    table = sp._predict_obs(s)
    return tuple(table[c] for c in sp.CELLS)


TASK_TABLE = {
    "A_separable": Task87(
        "A_separable", "latent_via_x2", ("x1", "x2"), infer87.IDENTIFIED, "latent_via_x2", 600,
        _lc_mediator_cells(), {("x1", 1): 0.50, ("x2", 1): 0.98},
        note="observation cannot choose; the authorised interventions can"),
    "B_obs_only": Task87(
        "B_obs_only", "latent_via_x2", (), infer87.UNDERDETERMINED, None, 600,
        _lc_mediator_cells(), {},
        note="too few authorised experiments: the answer must stay open"),
    "C_equivalence": Task87(
        "C_equivalence", "latent_proxy_x2", ("x1", "x2"), infer87.UNDERDETERMINED, None, 600,
        _lc_mediator_cells(), {("x1", 1): 0.51, ("x2", 1): 0.51},
        note="'a copy' and 'driven by the class' predict the same experiments: genuinely equivalent"),
    "D_inconsistent": Task87(
        "D_inconsistent", "latent_via_x2", ("x1", "x2"), infer87.CONTRADICTED, None, 600,
        _lc_mediator_cells(), {("x1", 1): 0.95, ("x2", 1): 0.51},
        note="the executor swapped the two variables: the observations are explained but every "
             "explanation is refuted, so the evidence is inconsistent rather than incomplete"),
    "E_underpowered": Task87(
        "E_underpowered", "latent_via_x2", ("x1", "x2"), infer87.INSUFFICIENT_EVIDENCE, None, 40,
        _lc_mediator_cells(), {("x1", 1): 0.50, ("x2", 1): 0.98},
        note="forty rows cannot support the tests"),
    "F_positive": Task87(
        "F_positive", "cause_x1", ("x1",), infer87.IDENTIFIED, "cause_x1", 600,
        _cause_x1_cells(), {("x1", 1): 0.85},
        note="a plain, well-powered, in-grammar truth: the machine must still be able to say yes"),
}


def observe(task: Task87, seed: int) -> list:
    cells = {c: task.cells[i] for i, c in enumerate(sp.CELLS)}
    return verify87.sample_cells(cells, task.n_obs, task.name, seed)


def measure(task: Task87, seed: int) -> dict:
    """Draw the experimental result from the declared truth, with sampling error."""
    out = {}
    for (variable, value), truth_p in task.measured.items():
        state = sp.stable_seed("measure", task.name, variable, value, seed)
        n = 1200
        hits = 0
        for _ in range(n):
            state = (state * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
            if ((state >> 11) / float(2 ** 53)) < truth_p:
                hits += 1
        p = hits / n
        out[(variable, value)] = {"variable": variable, "value": value, "n": n, "p": p,
                                  "se": math.sqrt(max(p * (1 - p), 1e-9) / n)}
    return out


def run_task(name: str, seed: int = 101) -> dict:
    task = TASK_TABLE[name]
    rows = observe(task, seed)
    measured = measure(task, seed) if task.allowed else {}
    verdict = infer87.infer(rows, measured, wide=task.wide)
    survivors = [s.key() for s in verdict.survivors]
    correct = verdict.state == task.expected_state
    if task.expected_survivor:
        correct = correct and any(task.expected_survivor in s for s in survivors)
    hard = infer87.hard_claim(verdict)
    # the alpha.86 style answer: always name one structure
    hard_error = hard is not None and task.expected_state != infer87.IDENTIFIED
    return {"task": name, "seed": seed, "state": verdict.state, "survivors": survivors,
            "expected_state": task.expected_state, "expected_survivor": task.expected_survivor,
            "correct": correct, "single_shot": None if hard is None else hard.key(),
            "hard_error": hard_error, "evidence": verdict.evidence, "note": verdict.notes}


def state_matrix(seeds=(101, 202, 303, 404, 505, 606, 707, 808)) -> dict:
    out = {}
    for name in TASKS:
        runs = [run_task(name, s) for s in seeds]
        states = [r["state"] for r in runs]
        out[name] = {
            "expected": TASK_TABLE[name].expected_state,
            "states": states,
            "state_agreement": {s: states.count(s) / len(states) for s in sorted(set(states))},
            "correct_rate": sum(1 for r in runs if r["correct"]) / len(runs),
            "hard_error_rate": sum(1 for r in runs if r["hard_error"]) / len(runs),
            "survivors_seed101": runs[0]["survivors"],
        }
    return out


# --------------------------------------------------------------------------------------------------
# attribution trials
# --------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Unit:
    x1: int
    x2: int
    y: int
    assigned: int | None = None


def _draw(state: int, p: float) -> tuple:
    state = (state * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
    return state, ((state >> 11) / float(2 ** 53)) < p


def trial(seed: int, n: int = 240, effect: float = 0.35, base: float = 0.30,
          assigned_share: float = 0.5, delivered_share: float | None = None,
          with_assignment: bool = True) -> tuple:
    """A randomised trial with a known assignment rule and a noisy execution."""
    state = sp.stable_seed("trial", seed)
    allocations, rows = [], []
    delivered = delivered_share if delivered_share is not None else assigned_share
    for u in range(n):
        state, r = _draw(state, assigned_share)
        arm = 1 if r else 0
        allocations.append(attrib87.Allocation(u, "x1", arm, assigned_share))
        # the executor applies the treatment with probability delivered/assigned
        apply_p = min(1.0, delivered / max(assigned_share, 1e-9)) if arm else \
            min(1.0, (1 - delivered) / max(1 - assigned_share, 1e-9))
        state, got = _draw(state, apply_p)
        applied = arm if got else 1 - arm
        state, noise = _draw(state, base + effect * applied)
        rows.append(Unit(applied, 0, 1 if noise else 0,
                         arm if with_assignment else None))
    return allocations, rows


def attribution_suite(seeds=(101, 202, 303)) -> dict:
    cases = {}

    def run(name, **kw):
        stages, blockers = [], []
        for s in seeds:
            alloc, rows = trial(s, **{k: v for k, v in kw.items() if k in
                                      ("n", "effect", "assigned_share", "delivered_share",
                                       "with_assignment")})
            ex = attrib87.Execution("x1", 1, kw.get("acked", True), kw.get("applied", 0.95))
            rec = attrib87.attribute(
                ex, rows,
                allocations=None if kw.get("drop_alloc") else alloc,
                declared_prob=None if kw.get("drop_alloc") else kw.get("assigned_share", 0.5),
                placebo=kw.get("placebo"), negative_control=kw.get("negative_control"),
                batch_agreement=kw.get("batch_agreement"))
            stages.append(rec.stage)
            blockers.extend(rec.blockers)
        cases[name] = {"stages": stages,
                       "stage_agreement": {x: stages.count(x) / len(stages) for x in set(stages)},
                       "blockers": sorted(set(blockers)),
                       "expected": kw.get("expected")}
        return cases[name]

    run("clean_randomised", expected=attrib87.CAUSALLY_ATTRIBUTED)
    run("no_allocation_record", drop_alloc=True, expected=attrib87.EFFECT_OBSERVED)
    run("allocation_mismatch", assigned_share=0.5, delivered_share=0.75,
        expected=attrib87.EFFECT_OBSERVED)
    run("placebo_not_null", placebo=(0.12, 0.03), expected=attrib87.EFFECT_OBSERVED)
    run("drift_not_null", negative_control=(0.14, 0.03), expected=attrib87.EFFECT_OBSERVED)
    run("executor_forged", applied=0.40, expected=attrib87.ACKNOWLEDGED)
    run("consistent_but_unassigned", with_assignment=False, batch_agreement=True,
        expected=attrib87.APPLIED)
    return cases


def attribution_correctness(cases: dict) -> dict:
    out = {}
    for name, c in cases.items():
        ok = all(s == c["expected"] for s in c["stages"])
        out[name] = {"expected": c["expected"], "stages": c["stages"], "correct": ok,
                     "blockers": c["blockers"]}
    return out


def run(seeds=(101, 202, 303, 404, 505, 606, 707, 808)) -> dict:
    truth_cells = {c: _lc_mediator_cells()[i] for i, c in enumerate(sp.CELLS)}
    # the model under audit is the declared truth, not a refit: otherwise the null carries the
    # fitting error and a correct verifier looks over-eager
    exact = sp.Structure("latent_via_x2", "lc_mediator", 2,
                         sp.Params((0.5, 0.5, 0.08, 0.92, 0.08, 0.92, 0.02, 0.98)), 0.0, 6,
                         description="the declared truth")
    power = verify87.power_study(truth_cells, ref=exact)
    cases = attribution_suite()
    return {"states": state_matrix(seeds), "attribution": attribution_correctness(cases),
            "power": power,
            "grammar": {"families": sorted({s.family for s in sp.grammar(observe(TASK_TABLE['A_separable'], 101))}),
                        "k_range": sorted({s.k for s in sp.grammar(
                            observe(TASK_TABLE["A_separable"], 101)) if s.k}),
                        "note": "the grammar is declared by the designer; the system chooses within "
                                "it and reports when nothing in it fits"}}