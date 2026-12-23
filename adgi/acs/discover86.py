"""Constructing a variable that nobody handed to the system.

alpha.85 could say "my space is incomplete" and then admit one pre-written family whose coupling set
was fixed in the source code. That is template matching with an honest label on it. This module does
the part that was missing: it decides *whether* a hidden common cause is needed at all, *which*
observed variables it couples, and *how many* hidden classes there are -- from data, with the
decisions recorded as derivations that can be replayed.

The ladder is:

    1. GAP          observational and interventional effects disagree -> something unobserved links
                    the treatment to the outcome
    2. COUPLING     conditioning on a covariate removes the dependence -> the hidden variable feeds
                    that covariate, not the outcome directly
    3. CARDINALITY  one class versus two, by BIC on the pair's joint distribution
    4. VERIFY       the constructed structure must predict the interventional null on a fresh batch

Refusals are first-class: if the gap cannot be established, or the conditional tests are underpowered,
the answer is "cannot construct", not a plausible-looking invention.

Honest limitation, stated here rather than in a footnote: the family admitted at step 3 is a binary
latent class model, so the *form* of the explanation is still constrained. What is not constrained is
whether there is a hidden variable, what it couples, and how many classes it has.
"""
from __future__ import annotations

import dataclasses
import math

ALPHA = 0.01              # significance for independence tests (pre-registered)
GAP_Z = 2.5               # how far the observational and interventional effects must part
CARD_ALPHA = 0.001        # likelihood-ratio significance required before claiming two classes
MIN_ROWS = 120            # below this, conditional tests are treated as underpowered
EPS = 1e-9


# ---------------------------------------------------------------- statistics
def _gammainc_upper(s, x):
    """Regularised upper incomplete gamma, enough of it to turn a G statistic into a p-value."""
    if x <= 0:
        return 1.0
    if x < s + 1.0:
        term = 1.0 / s
        total = term
        n = 1
        while abs(term) > 1e-12 * abs(total) and n < 500:
            term *= x / (s + n)
            total += term
            n += 1
        return 1.0 - total * math.exp(-x + s * math.log(x) - math.lgamma(s))
    b = x + 1.0 - s
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - s)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h * math.exp(-x + s * math.log(x) - math.lgamma(s))


def chi2_sf(stat, df):
    return _gammainc_upper(df / 2.0, stat / 2.0)


def _table(rows, a, b):
    cells = {}
    for r in rows:
        key = (getattr(r, a), getattr(r, b))
        cells[key] = cells.get(key, 0) + 1
    return cells


def g_test(rows, a, b):
    """Independence of two binary variables. Returns (G, p, dof)."""
    cells = _table(rows, a, b)
    total = sum(cells.values())
    if total == 0:
        return 0.0, 1.0, 1
    rows_a = {}
    rows_b = {}
    for (va, vb), c in cells.items():
        rows_a[va] = rows_a.get(va, 0) + c
        rows_b[vb] = rows_b.get(vb, 0) + c
    g = 0.0
    used = 0
    for (va, vb), c in cells.items():
        expected = rows_a[va] * rows_b[vb] / total
        if expected > 0 and c > 0:
            g += 2.0 * c * math.log(c / expected)
    used = len(rows_a) * len(rows_b)
    dof = max(used - len(rows_a) - len(rows_b) + 1, 1)
    return g, chi2_sf(g, dof), dof


def conditional_g_test(rows, a, b, given):
    """Independence of a and b within each stratum of a third variable."""
    strata = {}
    for r in rows:
        strata.setdefault(getattr(r, given), []).append(r)
    g_total, dof_total = 0.0, 0
    for stratum in strata.values():
        if len(stratum) < 20:
            continue
        g, _, dof = g_test(stratum, a, b)
        g_total += g
        dof_total += dof
    if dof_total == 0:
        return 0.0, 1.0, 0
    return g_total, chi2_sf(g_total, dof_total), dof_total


def effect(rows, variable, outcome="y"):
    """P(outcome=1 | variable=1) - P(outcome=1 | variable=0), with a standard error."""
    a = [getattr(r, outcome) for r in rows if getattr(r, variable) == 1]
    b = [getattr(r, outcome) for r in rows if getattr(r, variable) == 0]
    if len(a) < 10 or len(b) < 10:
        return None
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    se = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    return {"diff": pa - pb, "se": se, "n": len(a) + len(b),
            "p_high": pa, "p_low": pb}


# ---------------------------------------------------------------- latent class
@dataclasses.dataclass(frozen=True)
class LatentClass:
    classes: tuple                 # probability of each class
    p_a: tuple                     # P(a=1 | class)
    p_b: tuple                     # P(b=1 | class)
    loglik: float
    bic: float
    k: int

    def marginals(self, a, b):
        """P(a|class) and P(b|class) as a dict, for reporting."""
        return {"class_prior": [round(x, 3) for x in self.classes],
                f"p_{a}_given_class": [round(x, 3) for x in self.p_a],
                f"p_{b}_given_class": [round(x, 3) for x in self.p_b]}

    def as_dict(self):
        return {"k": self.k, "loglik": round(self.loglik, 3), "bic": round(self.bic, 3),
                "class_prior": [round(x, 3) for x in self.classes],
                "p_first_given_class": [round(x, 3) for x in self.p_a],
                "p_second_given_class": [round(x, 3) for x in self.p_b]}


def _loglik(rows, a, b, params):
    prior, pa, pb = params
    total = 0.0
    for r in rows:
        va, vb = getattr(r, a), getattr(r, b)
        p = 0.0
        for k in range(len(prior)):
            p += prior[k] * (pa[k] if va else 1 - pa[k]) * (pb[k] if vb else 1 - pb[k])
        total += math.log(max(p, EPS))
    return total


def fit_latent_class(rows, a, b, k):
    """EM with deterministic restarts, so the fit is reproducible without a seed."""
    if k == 1:
        pa = sum(getattr(r, a) for r in rows) / len(rows)
        pb = sum(getattr(r, b) for r in rows) / len(rows)
        params = ([1.0], [min(max(pa, EPS), 1 - EPS)], [min(max(pb, EPS), 1 - EPS)])
        ll = _loglik(rows, a, b, params)
        n_params = 2
    else:
        best = None
        for split in (0.2, 0.35, 0.5, 0.65, 0.8):
            prior = [split, 1 - split]
            pa = [0.8, 0.2]
            pb = [0.8, 0.2]
            params = (prior, pa, pb)
            for _ in range(60):
                counts = [0.0] * 2
                num_a = [0.0] * 2
                num_b = [0.0] * 2
                for r in rows:
                    va, vb = getattr(r, a), getattr(r, b)
                    post = []
                    for i in range(2):
                        post.append(params[0][i] *
                                    (params[1][i] if va else 1 - params[1][i]) *
                                    (params[2][i] if vb else 1 - params[2][i]))
                    norm = sum(post) or EPS
                    post = [x / norm for x in post]
                    for i in range(2):
                        counts[i] += post[i]
                        num_a[i] += post[i] * va
                        num_b[i] += post[i] * vb
                prior = [c / len(rows) for c in counts]
                pa = [min(max(num_a[i] / max(counts[i], EPS), EPS), 1 - EPS) for i in range(2)]
                pb = [min(max(num_b[i] / max(counts[i], EPS), EPS), 1 - EPS) for i in range(2)]
                params = (prior, pa, pb)
            ll = _loglik(rows, a, b, params)
            if best is None or ll > best[0]:
                best = (ll, params)
        ll, params = best
        n_params = 5
    bic = -2.0 * ll + n_params * math.log(len(rows))
    return LatentClass(tuple(params[0]), tuple(params[1]), tuple(params[2]), ll, bic, k)


# ---------------------------------------------------------------- discovery
def do_effect(batch_low, batch_high, outcome="y"):
    """P(y | do(v=1)) - P(y | do(v=0)); the treatment is constant inside each batch by design."""
    a = [getattr(r, outcome) for r in batch_high]
    b = [getattr(r, outcome) for r in batch_low]
    if len(a) < 10 or len(b) < 10:
        return None
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    return {"diff": pa - pb, "se": math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b)),
            "n": len(a) + len(b)}


def gap(obs, batches):
    """Do the observational and interventional effects disagree? Returns one entry per variable.

    ``batches[v]`` must hold the two executed batches for ``v=0`` and ``v=1``: comparing the two
    sides of a single intervention is a category error, because inside one batch the treatment is
    constant by construction.
    """
    out = {}
    for variable, pair in batches.items():
        o = effect(obs, variable)
        d = do_effect(pair["0"], pair["1"])
        if o is None or d is None:
            out[variable] = {"status": "underpowered"}
            continue
        z = abs(o["diff"] - d["diff"]) / max(math.sqrt(o["se"] ** 2 + d["se"] ** 2), EPS)
        out[variable] = {"observational": round(o["diff"], 4),
                         "interventional": round(d["diff"], 4),
                         "discrepancy_z": round(z, 2),
                         "confounded": bool(z >= GAP_Z and abs(o["diff"]) >= 0.15
                                            and abs(d["diff"]) <= 0.12)}
    return out


def coupling(obs, treatment, candidates):
    """Which observed variable does the hidden term feed?

    If conditioning on some covariate makes the treatment and the outcome independent, the hidden
    variable works through that covariate. If nothing does, it links the treatment to the outcome.
    """
    g0, p0, _ = g_test(obs, treatment, "y")
    if p0 >= ALPHA:
        return {"status": "independent", "p_unconditional": round(p0, 4)}
    trials = []
    for other in candidates:
        if other == treatment:
            continue
        g, p, dof = conditional_g_test(obs, treatment, "y", other)
        trials.append({"given": other, "g": round(g, 2), "p": round(p, 4), "dof": dof})
    separating = [t for t in trials if t["p"] >= ALPHA]
    if separating:
        chosen = max(separating, key=lambda t: t["p"])
        return {"status": "mediate", "carrier": chosen["given"],
                "p_unconditional": round(p0, 4), "p_conditional": chosen["p"],
                "trials": trials,
                "note": f"conditioning on {chosen['given']} removes the dependence between "
                        f"{treatment} and y"}
    return {"status": "direct", "carrier": "y", "p_unconditional": round(p0, 4),
            "trials": trials,
            "note": "no observed covariate screens off the dependence"}


def discover(obs, batches, interventable, min_rows=MIN_ROWS) -> dict:
    """Propose a hidden variable, or refuse with a reason. Every step is recorded."""
    derivation = [{"step": "gap test", "detail": {}}]
    if len(obs) < min_rows:
        return {"proposal": None, "status": "underpowered",
                "reason": f"{len(obs)} rows is below the {min_rows}-row floor for conditional "
                          f"tests",
                "derivation": derivation}

    if not batches:
        return {"proposal": None, "status": "no_evidence",
                "reason": "not one experiment reached EFFECT_OBSERVED, so no gap can be tested; "
                          "an acknowledgement is not an application",
                "derivation": derivation}

    gaps = gap(obs, batches)
    derivation[0]["detail"] = gaps
    confounded = [v for v, g in gaps.items() if g.get("confounded")]
    if not confounded:
        return {"proposal": None, "status": "no_gap",
                "reason": "observational and interventional effects agree; nothing unobserved is "
                          "required",
                "derivation": derivation}

    treatment = max(confounded, key=lambda v: abs(gaps[v]["observational"]))
    others = [v for v in interventable if v != treatment] + ["x2", "z"]
    seen, candidates = set(), []
    for v in others:
        if v not in seen and v != treatment:
            seen.add(v)
            candidates.append(v)
    link = coupling(obs, treatment, candidates)
    derivation.append({"step": "coupling discovery", "detail": link})
    if link["status"] == "independent":
        return {"proposal": None, "status": "no_gap",
                "reason": "the treatment is independent of the outcome", "derivation": derivation}

    partner = link["carrier"]
    pair_rows = obs
    one = fit_latent_class(pair_rows, treatment, partner, 1)
    two = fit_latent_class(pair_rows, treatment, partner, 2)
    lrt = 2.0 * (two.loglik - one.loglik)
    p_card = chi2_sf(lrt, 3)
    margin = one.bic - two.bic
    derivation.append({"step": "cardinality (LRT + BIC)",
                       "detail": {"lrt": round(lrt, 2), "df": 3, "p": float(f"{p_card:.3g}"),
                                  "bic_margin": round(margin, 3)}})
    if p_card >= CARD_ALPHA or margin <= 0:
        return {"proposal": None, "status": "no_hidden_class",
                "reason": f"two classes do not earn their parameters (LRT p={p_card:.3g}, BIC "
                          f"margin {margin:.2f})",
                "derivation": derivation}

    proposal = {
        "hidden_variable": "U",
        "parents": sorted([treatment, partner]),
        "classes": 2,
        "treatment": treatment,
        "predicts": {"do_effect": 0.0,
                     "observational_effect": round(gaps[treatment]["observational"], 4)},
        "fit": {"k1": one.as_dict(), "k2": two.as_dict()},
        "marginals": two.marginals(treatment, partner),
    }
    derivation.append({"step": "proposal", "detail": {"parents": proposal["parents"],
                                                      "classes": 2}})
    return {"proposal": proposal, "status": "proposed", "reason": "a hidden common cause is "
            "required and its coupling set is identified", "derivation": derivation}


def verify(proposal, fresh_low, fresh_high) -> dict:
    """The constructed structure has to predict its own interventional null on unseen data.

    Two fresh batches are needed, one at each treatment value: inside a single batch the treatment
    is constant, so a one-batch comparison would be a category error (and silently underpowered).
    """
    d = do_effect(fresh_low, fresh_high)
    if d is None:
        return {"accepted": False, "reason": "the verification batches were underpowered"}
    predicted, observed = proposal["predicts"]["do_effect"], d["diff"]
    gap = abs(observed - predicted)
    z = gap / max(d["se"], EPS)
    accepted = z <= 3.0
    return {"accepted": bool(accepted), "predicted_do_effect": predicted,
            "observed_do_effect": round(observed, 4), "se": round(d["se"], 4),
            "z": round(z, 2),
            "reason": ("the structure predicts no interventional effect and the fresh batch agrees"
                       if accepted else
                       "the fresh batch still shows an effect the structure cannot explain")}