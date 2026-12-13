"""alpha.87: a verifier that is not blind to everything above the mean.

alpha.86's verifier asked one question -- did the outcome mean move -- and therefore accepted every
wrong structure that left the mean alone. The battery here asks seven, and the power study that goes
with it is the part that matters: a verifier that cannot fail is not evidence.
"""
from __future__ import annotations

import dataclasses
import math

from . import space87 as sp
from . import infer87

TESTS = ("mean", "second_moment", "covariance", "full_table", "symmetry",
         "conditional_independence", "time_split")

ALPHA = 0.001
MIN_CELL_EXPECTED = 5.0
PASS = "PASS"
FAIL = "FAIL"
POWER_INSUFFICIENT = "VERIFIER_POWER_INSUFFICIENT"


@dataclasses.dataclass(frozen=True)
class Sample:
    x1: int
    x2: int
    y: int


def sample_cells(cells: dict, n: int, *seed_parts) -> list:
    """Draw rows from an eight-cell table, deterministically."""
    rng_seed = sp.stable_seed("cells", *seed_parts)
    order = list(sp.CELLS)
    cum, acc = [], 0.0
    for cell in order:
        acc += cells.get(cell, 0.0)
        cum.append(acc)
    out = []
    state = rng_seed
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
        u = ((state >> 11) / float(2 ** 53))
        for cell, edge in zip(order, cum):
            if u <= edge:
                out.append(Sample(*cell))
                break
        else:
            out.append(Sample(*order[-1]))
    return out


def _counts(rows) -> dict:
    c = {cell: 0 for cell in sp.CELLS}
    for r in rows:
        c[(int(r.x1), int(r.x2), int(r.y))] += 1
    return c


def _z(diff, var) -> tuple:
    se = math.sqrt(max(var, 1e-12))
    return diff / se, se


def test_mean(rows, s) -> dict:
    c = _counts(rows)
    n = len(rows)
    obs = sum(v for k, v in c.items() if k[2]) / n
    pred = sum(p for k, p in s.predict_obs().items() if k[2])
    z, _ = _z(obs - pred, pred * (1 - pred) / n)
    return {"test": "mean", "stat": abs(z), "z": z, "reject": abs(z) > 3.0}


def test_second_moment(rows, s) -> dict:
    """Distribution of x1 + x2 + y: a two-moment summary that a mean shift can hide."""
    c = _counts(rows)
    n = len(rows)
    pred_cells = s.predict_obs()
    obs = [0.0] * 4
    exp = [0.0] * 4
    for cell, w in c.items():
        obs[sum(cell)] += w / n
    for cell, p in pred_cells.items():
        exp[sum(cell)] += p
    chi = sum((o - e) ** 2 / max(e, 1e-9) for o, e in zip(obs, exp))
    p = infer87.chi2_sf(chi, 3)
    return {"test": "second_moment", "stat": chi, "p": p, "reject": p < ALPHA}


def test_covariance(rows, s) -> dict:
    c = _counts(rows)
    n = len(rows)
    pred = s.predict_obs()
    worst = 0.0
    for i, j in ((0, 2), (1, 2)):
        o = sum(w for cell, w in c.items() if cell[i] and cell[j]) / n
        e = sum(p for cell, p in pred.items() if cell[i] and cell[j])
        z, _ = _z(o - e, max(e, 1e-6) * (1 - max(e, 1e-6)) / n)
        worst = max(worst, abs(z))
    return {"test": "covariance", "stat": worst, "z": worst, "reject": worst > 3.5}


FULL_TABLE_LIMIT = 25.0


def test_full_table(rows, s) -> dict:
    """Eight-cell chi-square.

    The fitted models here are found by EM, not by exact maximisation, so even the true structure
    leaves a residual chi-square of about 6-13 at n=600 (measured on null draws, recorded in the
    report). The limit is therefore calibrated on that null rather than read off a chi-square table:
    it is a heuristic screen, and it is described as one.
    """
    c = _counts(rows)
    n = len(rows)
    pred = s.predict_obs()
    chi = sum((c[cell] - n * pred[cell]) ** 2 / max(n * pred[cell], 1e-9) for cell in sp.CELLS)
    df = max(1, 7 - s.n_params)
    p = infer87.chi2_sf(chi, df)
    return {"test": "full_table", "stat": chi, "df": df, "p": p,
            "reject": chi > FULL_TABLE_LIMIT}


def test_symmetry(rows, s) -> dict:
    """XOR-shaped error: the mean and both marginals can be perfect while the cross cells swap."""
    c = _counts(rows)
    n = len(rows)
    pred = s.predict_obs()
    o = (c[(0, 1, 0)] + c[(0, 1, 1)]) - (c[(1, 0, 0)] + c[(1, 0, 1)])
    e = n * ((pred[(0, 1, 0)] + pred[(0, 1, 1)]) - (pred[(1, 0, 0)] + pred[(1, 0, 1)]))
    var = n * ((pred[(0, 1, 0)] + pred[(0, 1, 1)]) + (pred[(1, 0, 0)] + pred[(1, 0, 1)]))
    z, _ = _z(o - e, var)
    return {"test": "symmetry", "stat": abs(z), "z": z, "reject": abs(z) > 3.5}


def _cell(target, v, given, g, other, w):
    cell = [0, 0, 0]
    cell[target] = v
    cell[given] = g
    cell[other] = w
    return tuple(cell)


def _assoc(counts, target, given, other) -> float:
    """Worst association z between ``target`` and ``other`` inside the strata of ``given``."""
    worst = 0.0
    for g in (0, 1):
        t = {}
        for v in (0, 1):
            for w in (0, 1):
                t[(v, w)] = counts[_cell(target, v, given, g, other, w)]
        n_s = sum(t.values())
        if n_s < 20:
            continue
        a, b = t[(1, 1)], t[(1, 0)]
        cc, d = t[(0, 1)], t[(0, 0)]
        p1 = (a + b) / n_s
        p2 = (a + cc) / n_s
        e = n_s * p1 * p2
        den = math.sqrt(max(n_s * p1 * (1 - p1) * p2 * (1 - p2), 1e-9))
        worst = max(worst, abs((a - e) / den))
    return worst


def test_conditional_independence(rows, s) -> dict:
    """The data may show an association the model says should be absent -- or the reverse."""
    c = _counts(rows)
    pred = s.predict_obs()
    n = len(rows)
    model_counts = {cell: n * p for cell, p in pred.items()}
    excess = 0.0
    for target, given, other in ((0, 1, 2), (1, 0, 2)):
        excess = max(excess, _assoc(c, target, given, other) - _assoc(model_counts, target, given, other))
    return {"test": "conditional_independence", "stat": excess, "z": excess,
            "reject": excess > 3.5}


def test_time_split(rows, s) -> dict:
    """A pooled fit can hide a mechanism that changed halfway through."""
    n = len(rows)
    if n < 40:
        return {"test": "time_split", "stat": 0.0, "p": 1.0, "reject": False, "skipped": True}
    half = n // 2
    a, b = _counts(rows[:half]), _counts(rows[half:])
    na, nb = half, n - half
    chi = 0.0
    for cell in sp.CELLS:
        tot = a[cell] + b[cell]
        if tot == 0:
            continue
        ea = tot * na / n
        eb = tot * nb / n
        chi += (a[cell] - ea) ** 2 / ea + (b[cell] - eb) ** 2 / eb
    p = infer87.chi2_sf(chi, 7)
    return {"test": "time_split", "stat": chi, "df": 7, "p": p, "reject": p < ALPHA}


BATTERY = (test_mean, test_second_moment, test_covariance, test_full_table,
           test_symmetry, test_conditional_independence, test_time_split)


def audit(rows, structure) -> dict:
    """Run the battery. An unpowered battery says so instead of reporting a pass."""
    c = _counts(rows)
    n = len(rows)
    pred = structure.predict_obs()
    thin = [cell for cell in sp.CELLS if n * pred[cell] < MIN_CELL_EXPECTED]
    results = [t(rows, structure) for t in BATTERY]
    rejected = [r["test"] for r in results if r["reject"]]
    if rejected:
        verdict = FAIL              # a rejection is a rejection, sparse cells or not
    elif n < 120 or len(thin) > 3:
        verdict = POWER_INSUFFICIENT
    else:
        verdict = PASS
    return {"verdict": verdict, "rejected_by": rejected, "tests": results,
            "n": n, "thin_cells": len(thin)}


def audit_mean_only(rows, structure) -> dict:
    """The alpha.86 verifier, kept so the difference can be measured rather than asserted."""
    r = test_mean(rows, structure)
    return {"verdict": FAIL if r["reject"] else PASS, "rejected_by": ["mean"] if r["reject"] else [],
            "n": len(rows)}


# --------------------------------------------------------------------------------------------------
# adversaries: wrong structures that the old verifier could not see
# --------------------------------------------------------------------------------------------------
def _drop_y(cells, share=0.08):
    """Lower the outcome mean without touching anything else -- the error alpha.86 could see."""
    out = {}
    for (a, b, y), p in cells.items():
        if y == 1:
            out[(a, b, 0)] = out.get((a, b, 0), 0.0) + p * share
            out[(a, b, 1)] = p * (1 - share)
        else:
            out[(a, b, y)] = p
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def _move(out, src, dst, delta):
    out[src] -= delta
    out[dst] = out.get(dst, 0.0) + delta


def _covariance(cells, share=0.40):
    """Break the x2-y association while holding the outcome mean fixed."""
    out = dict(cells)
    for a in (0, 1):
        d = out[(a, 1, 1)] * share
        _move(out, (a, 1, 1), (a, 1, 0), d)
        _move(out, (a, 0, 0), (a, 0, 1), d)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def _higher_order(cells, share=0.30):
    """A three-way interaction: y flips inside (1,1) and (0,0) but not in the cross cells."""
    out = dict(cells)
    d = min(out[(1, 1, 1)], out[(0, 0, 0)]) * share
    _move(out, (1, 1, 1), (1, 1, 0), d)
    _move(out, (0, 0, 0), (0, 0, 1), d)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def _xor_basis(cells, share=0.03):
    """The XOR-shaped error: y flips in the cross cells, mass for mass, in opposite directions.

    Every marginal and the outcome mean are preserved exactly, which is why a mean-only verifier
    reports a clean pass. This is the class alpha.86 accepted 8 times out of 8.
    """
    out = dict(cells)
    d = min(out[(0, 1, 1)], out[(1, 0, 0)]) * share
    _move(out, (0, 1, 1), (0, 1, 0), d)
    _move(out, (1, 0, 0), (1, 0, 1), d)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


ADVERSARIES = {
    "mean_shift": (_drop_y, (0.04, 0.08, 0.12)),
    "covariance": (_covariance, (0.25, 0.40, 0.60)),
    "higher_order": (_higher_order, (0.60, 0.80, 0.95)),
    "xor_symmetry": (_xor_basis, (0.25, 0.50, 0.90)),
    "time_shift": (lambda cells, k: _xor_basis(cells, k), (0.20, 0.45, 0.70)),
}


def power_study(truth_cells: dict, n: int = 600, ref=None,
                seeds=(101, 202, 303, 404, 505, 606, 707, 808)) -> dict:
    """Detection rate of each verifier against wrong structures, at three perturbation sizes.

    A single number would hide the thing that matters: the verifier has a floor, and below that
    floor it does not see the error. The table reports the floor instead of the average.
    """
    base = {k: v for k, v in truth_cells.items()}
    truth_rows = sample_cells(base, n, "truth")
    if ref is None:
        ref = _structure_from(cells=base, rows=truth_rows)
    fp = sum(1 for _ in seeds if audit(sample_cells(base, n, "truth", _), ref)["verdict"] == FAIL)
    fp_old = sum(1 for _ in seeds
                 if audit_mean_only(sample_cells(base, n, "truth", _), ref)["verdict"] == FAIL)

    table = {}
    for name, (make, strengths) in ADVERSARIES.items():
        rows_out = {}
        for k in strengths:
            adv_cells = make(base, k)
            max_shift = max(abs(adv_cells[c] - base[c]) for c in sp.CELLS)
            new = old = 0
            for sd in seeds:
                if name == "time_shift":
                    rows = (sample_cells(base, n // 2, "adv", name, k, sd)
                            + sample_cells(adv_cells, n - n // 2, "adv", name, k, sd))
                else:
                    rows = sample_cells(adv_cells, n, "adv", name, k, sd)
                if audit(rows, ref)["verdict"] == FAIL:
                    new += 1
                if audit_mean_only(rows, ref)["verdict"] == FAIL:
                    old += 1
            rows_out[f"{k:g}"] = {"new_battery": new / len(seeds),
                                  "mean_only": old / len(seeds),
                                  "max_cell_shift": round(max_shift, 4)}
        table[name] = rows_out
    return {"n": n, "seeds": list(seeds), "reference": ref.key(),
            "false_positive_new": fp / len(seeds),
            "false_positive_mean_only": fp_old / len(seeds), "detection": table}


def _structure_from(cells, rows):
    """The best-fitting structure for a table, used as the reference hypothesis."""
    cands = sp.grammar(rows)
    return max(cands, key=lambda s: s.fit_loglik)