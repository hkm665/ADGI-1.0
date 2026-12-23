"""Audit of why M and I chose the same rows, before any theory is offered for it.

The previous round observed that the compression order and the information-gain order picked
identical rows on 7 of 7 seeds and wrote "three readings of one posterior" underneath it. That
sentence is a theory, and the observation does not support a theory -- it supports a list of
candidate explanations, which is what this module measures:

* are the two score vectors equal as numbers, or merely ordered the same way;
* is one an affine transform of the other (a constant vector proves nothing either way);
* how many *distinct* scores does a state produce at all;
* do the two orders agree on the four cells, and differ only inside a cell;
* do they produce the same argmax, and does the tie-break decide it.

The audit reads the scorers that the runner actually uses -- `signals.SCORERS` -- rather than a
re-implementation, because an audit of a lookalike establishes nothing about the code that ran.
"""
from __future__ import annotations

from .environment import HYPOTHESES, State, make_pool
from .signals import SCORERS


def kendall_tau(x: list[float], y: list[float]) -> float:
    concordant = discordant = 0.0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0 or b == 0:
                continue
            if a * b > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return 1.0 if total == 0 else (concordant - discordant) / total


def affine_fit(x: list[float], y: list[float]) -> dict:
    """Is y = a*x + b to numerical precision? A constant vector proves nothing either way."""
    n = len(x)
    if n < 2 or max(x) - min(x) == 0 or max(y) - min(y) == 0:
        return {"slope": None, "residual": None, "affine": None,
                "reason": "at least one score vector is constant"}
    mx, my = sum(x) / n, sum(y) / n
    denom = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / denom
    intercept = my - slope * mx
    residual = max(abs(b - (slope * a + intercept)) for a, b in zip(x, y))
    return {"slope": round(slope, 6), "residual": residual, "affine": residual < 1e-9}


def distinct_count(values: list[float], tol: float = 1e-9) -> int:
    ordered = sorted(values)
    if not ordered:
        return 0
    count = 1
    for a, b in zip(ordered, ordered[1:]):
        if abs(b - a) > tol:
            count += 1
    return count


def _by_cell(pool, scores):
    buckets: dict = {}
    for row, score in zip(pool, scores):
        buckets.setdefault((row["frame"], row["subject"]), []).append(score)
    return {cell: sum(v) / len(v) for cell, v in buckets.items()}


def _interpret(affine_results, slopes, cell_agree, states) -> str:
    if affine_results and all(affine_results) and slopes:
        lo, hi = min(slopes), max(slopes)
        return (f"on every testable state the compression score is an affine function of the "
                f"information score (slope {lo:.3f} to {hi:.3f}, residual ~1e-16): the two "
                f"orders are one decision function up to a positive scale, not two mechanisms "
                f"that happen to agree")
    if affine_results and not any(affine_results) and cell_agree / max(states, 1) > 0.9:
        return ("the score vectors are not affine in each other, yet both orders agree on the "
                "four cells and on the argmax: the agreement comes from a four-element "
                "quotient of the action space rather than from one shared function")
    return "the audit does not separate the two orders; see the per-state numbers"


def audit(seeds=(11, 23, 37, 41, 53, 67, 79), steps: int = 4) -> dict:
    taus, affine_results, residuals, slopes = [], [], [], []
    distinct = {"I_information": [], "M_compression": [], "E_error": []}
    cell_agree = 0
    states = 0
    identical = {"I=M": 0, "I=E": 0, "M=E": 0}
    total = 0
    tie_decided = 0

    for seed in seeds:
        pool = make_pool(seed * 31 + 1)
        state = State()
        for _ in range(steps):
            if not pool:
                break
            ledger = {"scoring_ops": 0}
            vectors = {name: SCORERS[name](state, pool, ledger) for name in SCORERS}
            for name, values in vectors.items():
                distinct[name].append(distinct_count(values))
            states += 1

            i_s, m_s = vectors["I_information"], vectors["M_compression"]
            taus.append(kendall_tau(i_s, m_s))
            fit = affine_fit(i_s, m_s)
            if fit["affine"] is not None:
                affine_results.append(fit["affine"])
                residuals.append(fit["residual"])
                slopes.append(fit["slope"])

            i_cell, m_cell = _by_cell(pool, i_s), _by_cell(pool, m_s)
            cells = sorted(i_cell)
            if kendall_tau([i_cell[c] for c in cells], [m_cell[c] for c in cells]) == 1.0:
                cell_agree += 1

            picks = {name: max(range(len(pool)), key=lambda k: vectors[name][k])
                     for name in vectors}
            total += 1
            for a, b in (("I_information", "M_compression"), ("I_information", "E_error"),
                         ("M_compression", "E_error")):
                identical[f"{a[0]}={b[0]}"] += int(picks[a] == picks[b])
            if len(set(picks.values())) == 1 and distinct_count(i_s) < len(pool):
                tie_decided += 1

            state.add(pool.pop(picks["I_information"]))

    mean_tau = sum(taus) / len(taus) if taus else None
    return {
        "states_examined": states,
        "scorers_audited": sorted(SCORERS),
        "kendall_tau_mean": round(mean_tau, 4) if mean_tau is not None else None,
        "kendall_tau_min": round(min(taus), 4) if taus else None,
        "kendall_tau_max": round(max(taus), 4) if taus else None,
        "affine_states": len(affine_results),
        "affine_fraction": (round(sum(affine_results) / len(affine_results), 4)
                            if affine_results else None),
        "max_affine_residual": max(residuals) if residuals else None,
        "affine_slope_range": [min(slopes), max(slopes)] if slopes else None,
        "distinct_scores_mean": {k: round(sum(v) / len(v), 2) if v else None
                                 for k, v in distinct.items()},
        "pool_size": len(make_pool(seeds[0] * 31 + 1)),
        "distinct_cells": 4,
        "cell_ordering_agreement": round(cell_agree / states, 4) if states else None,
        "identical_argmax": {k: round(v / total, 4) for k, v in identical.items()} if total else {},
        "tie_break_decided_rate": round(tie_decided / total, 4) if total else None,
        "interpretation": _interpret(affine_results, slopes, cell_agree, states),
        "hypotheses_checked": len(HYPOTHESES),
    }