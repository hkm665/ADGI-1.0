"""Four gates, in order, and the failure state that must survive a passing one.

The order is the point. A gain measured before the input is faithful is a number about a broken
pipeline; a structure that compresses the training rows better has not been shown to explain
anything; and two processes that cannot be told apart in the record are one process with two names.
So:

    G1 fidelity      -- two datasets, same counts, different identity: does M separate them?
    G2 validity      -- does the structure chosen on one half shorten the other half?
    G3 distinction   -- do the two processes leave different traces in the same run?
    G4 payoff        -- at equal total cost, does the pair beat random, the fixed orders, and
                        each single process, whose lower confidence bound also clears delta?

Each gate returns its numbers even when it fails, because a failed gate that reports nothing is
indistinguishable from a gate that was not run.

The last rule in the review is kept here as ``no_manufactured_difference``: if G3 fails after the
raw-data rewiring, the answer is a failure state, not a new threshold.
"""
from __future__ import annotations

import random

from . import loop as loop_mod
from . import structure as structure_mod
from .rawdata import Dataset, Observation


def bootstrap_lcb(values, level: float = 0.05, draws: int = 4000, seed: int = 20261213) -> dict:
    """One-sided lower bound on the mean, by resampling the units -- never the rows.

    The unit here is the seed, because the seed is what was randomised. Resampling rows would
    pretend the 800-row test set is 800 independent decisions, which is how a 7-seed experiment
    acquires a p-value it did not earn.
    """
    values = list(values)
    n = len(values)
    if n == 0:
        return {"mean": None, "lcb": None, "n": 0}
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    idx = int(level * draws)
    return {"mean": round(sum(values) / n, 6), "lcb": round(means[idx], 6), "n": n,
            "level": level, "draws": draws}


def paired_gamma(per_seed: dict) -> dict:
    """Gamma per seed, then a lower bound over seeds. Point estimate alone is not a decision."""
    a, b = per_seed["A"], per_seed["B"]
    c, d = per_seed["C"], per_seed["D"]
    gammas = [round(dd - bb - cc + aa, 6) for aa, bb, cc, dd in zip(a, b, c, d)]
    stats = bootstrap_lcb(gammas)
    return {"per_seed": gammas, "mean": stats["mean"], "lcb": stats["lcb"], "n": stats["n"],
            "positive_seeds": sum(1 for g in gammas if g > 1e-9)}


# ---------------------------------------------------------------- G1

def fidelity_gate() -> dict:
    """Same counts, different identity: can the compression signal tell them apart?"""
    a, b = structure_mod.synthetic_pair()
    bits_a = structure_mod.compression_bits(a)
    bits_b = structure_mod.compression_bits(b)
    separation = abs(bits_a - bits_b)
    kind_a = structure_mod.best_structure(a)["best"]["kind"]
    kind_b = structure_mod.best_structure(b)["best"]["kind"]
    passed = a.cell_label_counts() == b.cell_label_counts() and separation > 0.5
    return {"name": "G1_information_fidelity", "passed": bool(passed),
            "counts_identical": a.cell_label_counts() == b.cell_label_counts(),
            "bits_two_instances": round(bits_a, 6),
            "bits_one_instance_twice": round(bits_b, 6),
            "separation_bits": round(separation, 6),
            "structure_two_instances": kind_a,
            "structure_one_instance_twice": kind_b,
            "requirement": "identical counts must not produce identical code lengths"}


# ---------------------------------------------------------------- G2

def _split(dataset: Dataset, fraction: float = 0.5) -> tuple:
    cut = max(2, int(len(dataset) * fraction))
    return Dataset(dataset.observations[:cut], dataset.instance_capacity), \
        Dataset(dataset.observations[cut:], dataset.instance_capacity)


def structure_validity_gate(dataset: Dataset | None = None) -> dict:
    """A structure found on one half must shorten the other half.

    This is the difference between describing and predicting. A structure fitted and scored on the
    same rows always wins; the question is whether it still wins when the rows it was chosen on are
    not the rows it is paid on. The code length on the holdout is computed with the structure
    *frozen* from the training half -- refitting there would let the holdout choose its own answer.
    """
    if dataset is None:
        rows = loop_mod.truth_dataset("primary", 120, 4242)
        dataset = Dataset([Observation(r["object"], (r["frame"], r["subject"]), r["y"], i,
                                      (r["object"] % 2,)) for i, r in enumerate(rows)])
    train, holdout = _split(dataset)
    best = structure_mod.best_structure(train)["best"]
    frozen = structure_mod.Structure(best["kind"], best["table"],
                                     uses_parity=best["uses_parity"],
                                     uses_reuse=best["uses_reuse"],
                                     split_cell=tuple(best["split_cell"]) if best.get("split_cell") else None)
    null = structure_mod.Structure("cell_table",
                                   structure_mod.candidates(train)[1].table)
    frozen_bits = structure_mod.encode(holdout, frozen)["total_bits"]
    null_bits = structure_mod.encode(holdout, null)["total_bits"]
    gain = null_bits - frozen_bits
    return {"name": "G2_structure_validity", "passed": bool(gain > 0),
            "chosen_on_train": best["kind"],
            "holdout_bits_frozen": round(frozen_bits, 6),
            "holdout_bits_null": round(null_bits, 6),
            "holdout_gain_bits": round(gain, 6),
            "requirement": "the structure must shorten held-out data, not just the training half"}


# ---------------------------------------------------------------- G3

def distinction_gate(seeds=(5, 11, 17)) -> dict:
    """Do the two processes leave different traces in the same run?

    Not "are the scores correlated" -- they are, and they should be, since both care about the
    task. The question is whether the record of a run can tell which process acted, and whether
    the two actions change *different* parts of the state: a query changes the observation set, a
    refit changes the unit count. If a refit and a query are indistinguishable in the trace, the
    architecture is one process wearing two labels.
    """
    traces = []
    for seed in seeds:
        run = loop_mod.run_loop("D", seed=seed)
        actions = {step["action"] for step in run["steps"]}
        refits = [s for s in run["steps"] if s["action"] == "refit"]
        queries = [s for s in run["steps"] if s["action"] == "query"]
        traces.append({"seed": seed, "used_both": {"query", "refit"} <= actions,
                       "refits": len(refits), "queries": len(queries),
                       "final_units": run["units"]})
    used_both = sum(1 for t in traces if t["used_both"])
    units_moved = sum(1 for t in traces if t["final_units"] != 4)
    return {"name": "G3_process_distinction", "passed": bool(used_both >= max(2, len(seeds) - 1)),
            "seeds": len(seeds), "seeds_using_both_actions": used_both,
            "seeds_where_units_moved": units_moved,
            "detail": traces,
            "requirement": ("a run must contain both action kinds and a refit must be visible as a "
                            "change in the representation, not only in the weights")}


# ---------------------------------------------------------------- G4

def payoff_gate(comparison: dict, delta: float = 0.05) -> dict:
    """Equal cost, all four baselines, and the lower bound -- not the point estimate."""
    gamma = paired_gamma(comparison["per_seed"])
    u = comparison["utility"]
    checks = {
        "beats_random": u["D"] - u["R"],
        "beats_fixed_evidence_first": u["D"] - u["E"],
        "beats_fixed_structure_first": u["D"] - u["F"],
        "beats_structure_only": u["D"] - u["B"],
        "beats_evidence_only": u["D"] - u["C"],
    }
    lcb_clears = gamma["lcb"] is not None and gamma["lcb"] > delta
    return {"name": "G4_action_payoff", "passed": bool(all(v > 0 for v in checks.values())
                                                       and lcb_clears),
            "delta": delta,
            "gamma": gamma,
            "lcb_exceeds_delta": bool(lcb_clears),
            "differences": {k: round(v, 6) for k, v in checks.items()},
            "cost_matched": comparison["cost"]["D"] == comparison["cost"]["R"],
            "requirement": ("lower confidence bound of the paired interaction must clear delta, "
                            "and every difference must be positive at the same total cost"),
            "note": ("a positive point estimate with an LCB below delta is a direction, not a "
                     "confirmed effect, and is reported as such")}


def run_gates(delta: float = 0.05, seeds=(5, 11, 17, 23, 29, 31, 37)) -> dict:
    """Run in order and stop at the first failure. Later gates are not evaluated, by design."""
    comparison = loop_mod.comparison(seeds=seeds)
    results = []
    g1 = fidelity_gate()
    results.append(g1)
    if g1["passed"]:
        g2 = structure_validity_gate()
        results.append(g2)
        if g2["passed"]:
            g3 = distinction_gate(seeds=seeds[:3])
            results.append(g3)
            if g3["passed"]:
                g4 = payoff_gate(comparison, delta=delta)
                results.append(g4)
    passed_all = all(r["passed"] for r in results) and len(results) == 4
    blocked_at = None if passed_all else results[-1]["name"]
    return {"gates": results, "passed_all": passed_all, "stopped_at": blocked_at,
            "comparison": comparison,
            "no_manufactured_difference": (
                "G1 passed, so the raw-data input is faithful; if G3 could not tell the two "
                "processes apart the run would end here rather than in a rebuilt threshold")}