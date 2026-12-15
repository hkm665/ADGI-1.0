"""Gap vector, conditional router, and a test of the router itself.

Two things live here and they must not be confused:

* `gap_vector` describes a state -- how much of the input is uncovered, how much of it the
  surviving hypotheses disagree about, and how far the evidence is from what a judgement
  needs. It is multi-label on purpose: a state can be uncovered *and* under-evidenced, and
  forcing one label would make the router silently solve the wrong problem.
* `validate_router` checks the describer. A misrouted state can keep all three signals
  working perfectly while they answer a question nobody asked, so the router is measured
  separately, on injected states with known gaps, including states with two gaps at once and
  a state whose gap is not one of the three.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .environment import HYPOTHESES, State, make_corpus

REQUIRED_INDEPENDENT_EVIDENCE = 3
EVIDENCE_UNIT_MIN_OBSERVATIONS = 3
SURVIVAL_WEIGHT = 0.1


@dataclass
class GapVector:
    coverage: float
    disagreement: float
    evidence: float
    surviving: list[str] = field(default_factory=list)

    def labels(self, *, cov: float = 0.5, dis: float = 0.3) -> list[str]:
        out = []
        if self.coverage >= cov:
            out.append("coverage")
        if self.disagreement >= dis:
            out.append("disagreement")
        if self.evidence >= 1.0:
            out.append("evidence")
        return out

    def as_dict(self) -> dict:
        return {"coverage": round(self.coverage, 4),
                "disagreement": round(self.disagreement, 4),
                "evidence": round(self.evidence, 4),
                "surviving": self.surviving}


def gap_vector(state: State, pool: list[dict]) -> GapVector:
    seen = {(row["frame"], row["subject"]) for row in state.observed}
    weights = state.weights()
    survivors = [name for name, w in weights.items() if w > SURVIVAL_WEIGHT]
    if not survivors:
        survivors = [state.map_hypothesis()]

    uncovered = sum(1 for row in pool if (row["frame"], row["subject"]) not in seen)
    # Disagreement is counted only where a prediction is already possible. Counting rows in
    # unseen cells as disputed as well would double-count every coverage gap as a disagreement.
    disputed = sum(
        1 for row in pool
        if (row["frame"], row["subject"]) in seen
        and len({HYPOTHESES[name](row) for name in survivors}) > 1)

    units: dict = {}
    for row in state.observed:
        units[(row["frame"], row["subject"])] = units.get((row["frame"], row["subject"]), 0) + 1
    independent = sum(1 for count in units.values() if count >= EVIDENCE_UNIT_MIN_OBSERVATIONS)
    shortfall = max(0, REQUIRED_INDEPENDENT_EVIDENCE - independent)

    n = max(len(pool), 1)
    return GapVector(coverage=uncovered / n, disagreement=disputed / n,
                     evidence=float(shortfall), surviving=sorted(survivors))


ROUTES = {
    "coverage": ("M_compression", "restructure or extend the representation"),
    "disagreement": ("I_information", "ask the input that separates the survivors"),
    "evidence": ("E_error", "acquire samples, test the prediction, look for a counterexample"),
}


@dataclass
class Route:
    signals: list[str]
    actions: list[str]
    stop: bool
    vector: GapVector

    def as_dict(self) -> dict:
        return {"signals": self.signals, "actions": self.actions,
                "stop": self.stop, "vector": self.vector.as_dict()}


def route(vector: GapVector) -> Route:
    """Multi-label routing. Several signals may apply, and none applying means stop."""
    labels = vector.labels()
    signals, actions = [], []
    for label in labels:
        signal, action = ROUTES[label]
        if signal not in signals:
            signals.append(signal)
        actions.append(action)
    return Route(signals=signals, actions=actions, stop=not labels, vector=vector)


@dataclass
class InjectedCase:
    name: str
    state: State
    pool: list[dict]
    expected: set[str]
    kind: str = "known"          # known | combined | unknown


def _state_from(rows: Iterable[dict]) -> State:
    state = State()
    for row in rows:
        state.add(row)
    return state


def build_cases(seed: int = 404) -> list[InjectedCase]:
    base = make_corpus(400, seed=seed)
    pool_all = base[:64]
    cases: list[InjectedCase] = []

    cases.append(InjectedCase("cold_start", State(), pool_all, {"coverage", "evidence"}))

    one_cell = [r for r in base if (r["frame"], r["subject"]) == (0, 0)][:12]
    cases.append(InjectedCase("single_cell_evidence", _state_from(one_cell),
                              [r for r in base if (r["frame"], r["subject"]) == (0, 0)][:32],
                              {"evidence"}))

    spread = []
    for cell in ((0, 0), (0, 1), (1, 0), (1, 1)):
        spread.extend([r for r in base if (r["frame"], r["subject"]) == cell][:4])
    # Ambiguity that survives is produced by a noisy cell, not by an unseen one: two tables
    # fit the evidence equally well and they disagree exactly where the pool can look.
    noisy = []
    for cell in ((0, 1), (1, 0), (1, 1)):
        noisy.extend([r for r in base if (r["frame"], r["subject"]) == cell][:4])
    mixed = [dict(r, y=1) for r in base if (r["frame"], r["subject"]) == (0, 0)][:3]
    mixed += [dict(r, y=0) for r in base if (r["frame"], r["subject"]) == (0, 0)][:2]
    noisy.extend(mixed)
    disputed_pool = [r for r in base if (r["frame"], r["subject"]) == (0, 0)][:32]
    cases.append(InjectedCase("noisy_cell_ambiguous", _state_from(noisy), disputed_pool,
                              {"disagreement"}, kind="known"))
    del spread

    resolved = []
    for cell in ((0, 0), (1, 1)):
        resolved.extend([r for r in base if (r["frame"], r["subject"]) == cell][:8])
    for cell in ((0, 1), (1, 0)):
        resolved.extend([r for r in base if (r["frame"], r["subject"]) == cell][:8])
    cases.append(InjectedCase("resolved", _state_from(resolved), pool_all, set(),
                              kind="known"))

    combined = _state_from(one_cell)
    cases.append(InjectedCase("combined_coverage_and_evidence", combined, pool_all,
                              {"coverage", "evidence"}, kind="combined"))

    # A gap that is not one of the three: the pool is covered, the survivors agree, and the
    # evidence is plentiful -- yet every candidate is a duplicate of one seen row, so no
    # action can add anything. The router should say nothing rather than force a label.
    saturated = []
    for cell in ((0, 0), (0, 1), (1, 0), (1, 1)):
        saturated.extend([r for r in base if (r["frame"], r["subject"]) == cell][:6])
    duplicate_pool = [dict(saturated[0]) for _ in range(32)]
    cases.append(InjectedCase("unknown_no_information_pool", _state_from(saturated),
                              duplicate_pool, set(), kind="unknown"))
    return cases


def validate_router(cases: list[InjectedCase] | None = None) -> dict:
    cases = cases or build_cases()
    labels = ("coverage", "disagreement", "evidence")
    tally = {name: {"tp": 0, "fp": 0, "fn": 0} for name in labels}
    rows = []
    for case in cases:
        vector = gap_vector(case.state, case.pool)
        produced = set(vector.labels())
        for name in labels:
            if name in produced and name in case.expected:
                tally[name]["tp"] += 1
            elif name in produced:
                tally[name]["fp"] += 1
            elif name in case.expected:
                tally[name]["fn"] += 1
        rows.append({"case": case.name, "kind": case.kind,
                     "expected": sorted(case.expected), "produced": sorted(produced),
                     "vector": vector.as_dict(),
                     "correct": produced == case.expected})
    per_label = {}
    for name, counts in tally.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        per_label[name] = {
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "false_alarms": fp, "misses": fn,
        }
    exact = sum(1 for row in rows if row["correct"]) / len(rows)
    unknown_ok = all(row["correct"] for row in rows if row["kind"] == "unknown")
    return {"cases": rows, "per_label": per_label,
            "exact_match_rate": round(exact, 4),
            "exact_match_passes": exact >= 0.85,
            "unknown_gap_not_forced": unknown_ok}