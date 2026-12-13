"""alpha.87: keep a set of surviving explanations, and say so when the set has more than one.

The single most important change from alpha.86 is that nothing here returns "the structure". It
returns a *state* plus the set of structures that survived, and it is allowed -- required -- to say
that the evidence cannot choose between them.
"""
from __future__ import annotations

import dataclasses
import math

from . import space87 as sp

IDENTIFIED = "IDENTIFIED"
UNDERDETERMINED = "UNDERDETERMINED"
MODEL_INCOMPLETE = "MODEL_INCOMPLETE"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
STATES = (IDENTIFIED, UNDERDETERMINED, MODEL_INCOMPLETE, CONTRADICTED, INSUFFICIENT_EVIDENCE)

ALPHA = 0.001          # per-test level for the eight-cell fit test
BIC_GAP = 12.0         # a structure is admissible when its BIC is within this of the best
MIN_ROWS = 120         # below this the tests have no power and the honest answer is refusal
DO_Z = 3.0             # an intervention prediction off by this many standard errors is refuted


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution, from the regularised incomplete gamma."""
    if x <= 0:
        return 1.0
    if df <= 0:
        return 0.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1:
        # series
        term = 1.0 / a
        total = term
        k = 1
        while k < 500 and term > 1e-14 * total:
            term *= z / (a + k)
            total += term
            k += 1
        return 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a))
    # continued fraction
    tiny = 1e-300
    b = z + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


@dataclasses.dataclass
class Verdict:
    state: str
    survivors: list
    admissible: list
    evidence: dict
    notes: str = ""
    def __str__(self):
        return f"{self.state}({'|'.join(s.key() for s in self.survivors) or '-'})"


def table_test(s, counts: dict) -> dict:
    """Eight-cell goodness of fit. This is the test that looks past the mean."""
    n = sum(counts.values()) or 1
    cells = s.predict_obs()
    chi = 0.0
    worst = 0.0
    for cell in sp.CELLS:
        e = n * cells[cell]
        o = counts[cell]
        chi += (o - e) ** 2 / max(e, 1e-9)
        worst = max(worst, abs(o - e) / math.sqrt(max(e, 1e-9)))
    df = max(1, len(sp.CELLS) - 1 - s.n_params)
    return {"chi2": chi, "df": df, "p": chi2_sf(chi, df), "worst_cell_z": worst}


def _bic(s, n) -> float:
    return -2 * s.fit_loglik + s.n_params * math.log(max(n, 2))


def admissible(structures, rows, counts) -> tuple:
    """Structures the observations do not rule out, judged by BIC gap *and* by the full table."""
    if not structures:
        return [], 0.0, {}
    n = len(rows)
    scored = [(_bic(s, n), s) for s in structures]
    best = min(b for b, _ in scored)
    out, rejected = [], {}
    for b, s in scored:
        if b - best > BIC_GAP:
            rejected[s.key()] = f"bic {b - best:.1f} > {BIC_GAP}"
            continue
        t = table_test(s, counts)
        if t["p"] < ALPHA:
            rejected[s.key()] = f"table chi2 p={t['p']:.2g}, worst cell z={t['worst_cell_z']:.1f}"
            continue
        out.append(s)
    return out, best, rejected


def measure(rows, variable: str, value: int) -> dict:
    """The realised outcome under one intervention: share of y=1 and its standard error."""
    n = len(rows)
    k = sum(1 for r in rows if int(getattr(r, "y")) == 1)
    p = k / n if n else 0.5
    se = math.sqrt(max(p * (1 - p), 1e-12) / max(n, 1))
    return {"variable": variable, "value": value, "n": n, "p": p, "se": se}


def infer(rows, measured: dict | None = None, wide: bool = True, grammar=None) -> Verdict:
    """Fit the grammar, keep what survives, and name the state of the surviving set."""
    measured = measured or {}
    counts = sp._counts(rows)
    n = len(rows)
    structures = grammar if grammar is not None else sp.grammar(rows, wide=wide)
    if n < MIN_ROWS:
        return Verdict(INSUFFICIENT_EVIDENCE, [], structures,
                       {"n": n, "min_rows": MIN_ROWS},
                       "the sample cannot separate these structures; refusing to choose")

    adm, best, rejected = admissible(structures, rows, counts)
    if not adm:
        return Verdict(MODEL_INCOMPLETE, [], [], {"bic_best": best, "rejected": rejected},
                       "every structure in the grammar is rejected by the observations")

    marg = sp._marginals(counts)
    # a model that already misses the observational table by delta cannot be refuted by an
    # interventional discrepancy smaller than delta; that residual is part of the tolerance
    residuals = {s.key(): max(abs(counts[cell] - n * s.predict_obs()[cell]) for cell in sp.CELLS) / n
                 for s in adm}
    survivors, killed = [], {}
    for s in adm:
        why = []
        for (variable, value), m in measured.items():
            pred = s.predict_do(variable, value, marg)
            # the prediction is itself estimated from the observational batch, so both variances
            # enter: comparing them with the measurement's alone would reject the true structure
            # whenever the two batches happen to differ by ordinary sampling noise.
            model_se = math.sqrt(max(pred * (1 - pred), 1e-9) / max(n, 1)) + residuals[s.key()]
            se = math.sqrt(m["se"] ** 2 + model_se ** 2)
            z = abs(pred - m["p"]) / max(se, 1e-9)
            if z > DO_Z:
                why.append(f"do({variable}={value}): pred {pred:.3f} vs measured {m['p']:.3f}, z={z:.1f}")
        if why:
            killed[s.key()] = why
        else:
            survivors.append(s)

    evidence = {
        "n": n,
        "bic_best": best,
        "admissible": [s.key() for s in adm],
        "rejected_by_observation": rejected,
        "rejected_by_intervention": killed,
        "measured": {f"do({k[0]}={k[1]})": round(v["p"], 4) for k, v in measured.items()},
        "observational_residual": {k: round(v, 4) for k, v in residuals.items()},
    }

    if not survivors:
        return Verdict(CONTRADICTED, [], adm, evidence,
                       "the observations are explained, but every explanation is refuted by the "
                       "interventions -- the evidence is inconsistent, not merely incomplete")

    buckets, _merged = sp.dedupe(survivors, marg)
    reps = [b["structure"] for b in buckets]
    evidence["behavioural_classes"] = [[b["structure"].key()] + b["merged"] for b in buckets]
    evidence["structures_surviving"] = [s.key() for s in survivors]
    if len(survivors) == 1:
        return Verdict(IDENTIFIED, survivors, adm, evidence,
                       f"exactly one structure survives: {survivors[0].key()}")
    if len(reps) == 1:
        return Verdict(UNDERDETERMINED, [b["structure"] for b in buckets], adm, evidence,
                       f"{len(survivors)} structures survive and they predict the same thing for "
                       f"every authorised experiment; the mechanism is not identified, only its "
                       f"behaviour is")
    return Verdict(UNDERDETERMINED, reps, adm, evidence,
                   f"{len(survivors)} structures in {len(reps)} behavioural classes survive; the "
                   f"authorised experiments do not separate them")


def hard_claim(verdict: Verdict):
    """The alpha.86 behaviour: pick the best-fitting structure and present it as the answer."""
    if not verdict.admissible:
        return None
    return max(verdict.admissible, key=lambda s: s.fit_loglik)
