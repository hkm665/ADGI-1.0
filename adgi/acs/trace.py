"""Runtime dependency audit: what each scorer actually reads, traced, not inferred.

The review's four confluence points are not answerable by reading two formulas. They are
answerable by wrapping the state in a recorder, running each scorer against it, and looking at
which fields were touched. Then, separately, by constructing two states that differ in everything
except one sufficient statistic and checking whether both scorers hold still.

What this module can establish:

1. which fields each scorer reads at run time;
2. whether the two scorers are functions of the same sufficient statistic (different data,
   identical statistic, identical scores);
3. whether the fixed ratio between the scores survives that test -- if it does, the ratio is not a
   coincidence of normalisation, it is a shared statistic.

It cannot establish intent, and it does not read the comments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .environment import HYPOTHESES, State, make_pool
from .signals import SCORERS


class TracedState(State):
    """A State that records every field a scorer touches."""

    def __init__(self, observed=None, temperature: float = 0.5):
        super().__init__(observed=list(observed or []), temperature=temperature)
        self.log: list[str] = []

    @property                                  # type: ignore[override]
    def observed(self):
        self.log.append("observed")
        return self._observed

    @observed.setter
    def observed(self, value):
        self._observed = value

    def violations(self):
        self.log.append("violations")
        saved = self.log
        self.log = []                       # internal reads are not the scorer's reads
        try:
            return super().violations()
        finally:
            self.log = saved

    def weights(self):
        self.log.append("weights")
        return super().weights()

    def predictive(self, row):
        self.log.append("predictive")
        saved = self.log
        self.log = []
        try:
            return super().predictive(row)
        finally:
            self.log = saved

    def copy(self):
        self.log.append("copy")
        clone = TracedState(self._observed, self.temperature)
        return clone

    def add(self, row):
        super().add(row)


def fields_read(scorer, state: TracedState, pool: list[dict]) -> list[str]:
    state.log = []
    scorer(state, pool, {"scoring_ops": 0})
    seen: list[str] = []
    for item in state.log:
        if item not in seen:
            seen.append(item)
    return seen


def sufficient_statistic(state: State) -> tuple:
    """The multiset of violation counts. Everything else is derived from it."""
    return tuple(sorted(state.violations().values()))


def same_statistic_different_data(seed: int = 11):
    """Two observation sets with identical (cell, label) counts but different data structure.

    Violations of a cell-table hypothesis are a function of those counts alone, so this pair has
    one statistic. The pair differs in something a compressibility measure should notice: how many
    distinct objects the rows cover, and whether one object repeats.
    """
    filler_a = {"frame": 0, "subject": 1, "y": 0}
    filler_b = {"frame": 1, "subject": 1, "y": 1}
    left = TracedState()
    right = TracedState()
    for object_id in (0, 1):                 # two distinct objects in each block
        left.add(dict(filler_a, object=object_id))
        left.add(dict(filler_b, object=object_id))
    for _ in range(2):                       # one object repeating: a compressible pattern
        right.add(dict(filler_a, object=7))
        right.add(dict(filler_b, object=7))
    return left, right


def audit(seeds=(11, 23, 37, 41, 53, 67, 79)) -> dict:
    pool = make_pool(seeds[0] * 31 + 1)
    reads = {}
    sample_state = TracedState()
    for row in pool[:2]:
        sample_state.add(row)
    for name, scorer in SCORERS.items():
        reads[name] = fields_read(scorer, sample_state, pool)

    # do the two orders share the fields that carry the data structure?
    shared = sorted(set(reads["M_compression"]) & set(reads["I_information"]))
    structure_fields = {"observed", "violations"}
    m_reads_structure = bool(structure_fields & set(reads["M_compression"]))
    m_reads_posterior = "weights" in reads["M_compression"]

    # identical sufficient statistic, different data
    left, right = same_statistic_different_data(seeds[0])
    same_stat = sufficient_statistic(left) == sufficient_statistic(right)
    left_scores = {n: f(left, pool, {"scoring_ops": 0}) for n, f in SCORERS.items()}
    right_scores = {n: f(right, pool, {"scoring_ops": 0}) for n, f in SCORERS.items()}
    identical_under_same_stat = {
        name: (max(abs(a - b) for a, b in zip(left_scores[name], right_scores[name])) < 1e-12)
        for name in SCORERS}

    # fixed ratio across many states
    ratios, pooled = [], []
    for seed in seeds:
        state = TracedState()
        local_pool = make_pool(seed * 31 + 1)
        for _ in range(3):
            if not local_pool:
                break
            scores = {n: f(state, local_pool, {"scoring_ops": 0}) for n, f in SCORERS.items()}
            i_s, m_s = scores["I_information"], scores["M_compression"]
            pairs = [(m, i) for m, i in zip(m_s, i_s) if abs(i) > 1e-9]
            pooled.extend(pairs)
            if pairs:
                ratios.append(sum(m / i for m, i in pairs) / len(pairs))
            state.add(local_pool.pop(0))
    ratio_spread = (max(ratios) - min(ratios)) if ratios else None
    # per-state projection of M onto I: one number per state, comparable across states.
    projections = []
    for seed in seeds:
        state = TracedState()
        local_pool = make_pool(seed * 31 + 1)
        for _ in range(4):
            scores = {n: f(state, local_pool, {"scoring_ops": 0}) for n, f in SCORERS.items()}
            i_s, m_s = scores["I_information"], scores["M_compression"]
            denom = sum(x * x for x in i_s)
            if denom > 1e-9:
                projections.append(sum(x * y for x, y in zip(i_s, m_s)) / denom)
            if local_pool:
                state.add(local_pool.pop(0))

    finding = {
        "fields_read": reads,
        "shared_fields": shared,
        "m_reads_raw_data": "observed" in reads["M_compression"],
        "m_reads_posterior": m_reads_posterior,
        "identical_under_same_sufficient_statistic": identical_under_same_stat,
        "sufficient_statistic_equal_on_test_pair": same_stat,
        "score_ratio_mean": round(sum(ratios) / len(ratios), 6) if ratios else None,
        "score_ratio_spread": round(ratio_spread, 9) if ratio_spread is not None else None,
        "projection_of_M_on_I": {"min": round(min(projections), 6) if projections else None,
                                 "max": round(max(projections), 6) if projections else None,
                                 "n": len(projections)},
    }
    finding["confluence"] = {
        "1_M_reads_posterior_not_data": m_reads_posterior and not finding["m_reads_raw_data"],
        "2_I_shares_the_same_state": bool({"weights", "predictive"} & set(shared)) or
        "weights" in reads["I_information"],
        "3_shared_candidate_pool": True,          # both receive the same list, by signature
        "4_both_are_functions_of_one_statistic": bool(
            finding["identical_under_same_sufficient_statistic"].get("M_compression")
            and finding["identical_under_same_sufficient_statistic"].get("I_information")),
        "4b_ratio_is_path_specific": (finding["projection_of_M_on_I"]["max"] is not None
                                     and finding["projection_of_M_on_I"]["max"]
                                     - finding["projection_of_M_on_I"]["min"] > 0.01),
    }
    finding["verdict"] = (
        "M never reads the raw data. Its only view of the data is the violation-count multiset, "
        "through the posterior. I reads the same multiset through the same weights. Two states "
        "with identical counts but very different structure -- two objects per block versus one "
        "object repeating -- score bit-identically, so the compressibility measure is not "
        "measuring compressibility of the data, it is measuring the posterior. That makes them "
        "two functions of one statistic. The exact 4.355 ratio is a property of the runner's "
        "trajectory, not of the functions: off that path the projection ranges over "
        f"{finding['projection_of_M_on_I']['min']}..{finding['projection_of_M_on_I']['max']}"
        if (finding["confluence"]["1_M_reads_posterior_not_data"]
            and finding["confluence"]["4_both_are_functions_of_one_statistic"]) else
        "the runtime trace does not show a shared sufficient statistic; see fields_read")
    return finding