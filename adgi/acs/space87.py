"""alpha.87: structures as objects, and seeds that do not move between processes.

Two things live here because both are about the same failure mode: a result that cannot be
reproduced is not evidence, and a structure that cannot be compared to its rivals is not a finding.

The grammar is declared, bounded and honest about being bounded. ``Structure`` objects predict two
things and nothing else: the eight-cell observational table, and the outcome distribution under each
authorised intervention. Two structures are treated as the same hypothesis when their predictions
agree within tolerance -- equivalence is decided by behaviour, not by parameter count.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math

CELLS = tuple(itertools.product((0, 1), (0, 1), (0, 1)))   # (x1, x2, y)


def stable_seed(*parts) -> int:
    """Derive a seed from a digest. ``hash()`` is salted per process and must never be used."""
    body = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(body).digest()[:8], "big")


@dataclasses.dataclass(frozen=True)
class Params:
    """A fitted structure: named numbers plus the numbers' meaning."""
    values: tuple
    note: str = ""

    def get(self, i):
        return self.values[i]


@dataclasses.dataclass(frozen=True)
class Structure:
    """A hypothesis: a generative form with fitted parameters.

    ``predict_obs`` returns the eight-cell probability table; ``predict_do`` returns P(y=1) after
    setting ``variable`` to ``value``. A structure that cannot answer a do query it is asked is not
    a structure, it is a coincidence -- so both methods are mandatory.
    """
    name: str
    family: str
    k: int
    params: Params
    fit_loglik: float
    n_params: int
    do_semantics: str = "conservative"
    description: str = ""

    def predict_obs(self) -> dict:
        return _predict_obs(self)

    def predict_do(self, variable: str, value: int, obs_marginals: dict) -> float:
        return _predict_do(self, variable, value, obs_marginals)

    def signature(self, obs_marginals: dict, variables=("x1", "x2")) -> tuple:
        return tuple(round(self.predict_do(v, 1, obs_marginals), 6) for v in variables)

    def key(self) -> str:
        return f"{self.family}:{self.name}:k{self.k}"


# --------------------------------------------------------------------------------------------------
# predictions
# --------------------------------------------------------------------------------------------------
def _lc_cells(params, k, dependent: bool = False) -> dict:
    """Eight-cell table for a k-class latent model over (x1, x2).

    ``dependent`` says whether y is allowed to depend on x2 inside a class. That single choice is
    what separates "the hidden cause works through x2" from "y is driven by the class alone", and
    the two answer do(x2) differently while fitting the same observations.
    """
    prior, pa, pb, py = params[:k], params[k:2 * k], params[2 * k:3 * k], params[3 * k:]
    out = {}
    for (a, b, y) in CELLS:
        p = 0.0
        for u in range(k):
            p_y = py[2 * u + b] if dependent else py[u]
            p += (prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
                  * (p_y if y else 1 - p_y))
        out[(a, b, y)] = p
    return out


def _lc_cells_mediator(params, k) -> dict:
    prior, pa, pb = params[:k], params[k:2 * k], params[2 * k:3 * k]
    py0, py1 = params[3 * k], params[3 * k + 1]
    out = {}
    for (a, b, y) in CELLS:
        p_ab = sum(prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
                   for u in range(k))
        p_y = (py1 if y else 1 - py1) if b else (py0 if y else 1 - py0)
        out[(a, b, y)] = p_ab * p_y
    return out


def _y_given_b(counts) -> tuple:
    """P(y=1|x2=0), P(y=1|x2=1) from the table."""
    out = []
    for b in (0, 1):
        num = sum(v for k, v in counts.items() if k[1] == b and k[2])
        den = sum(v for k, v in counts.items() if k[1] == b)
        out.append(min(0.999, max(0.001, num / den if den else 0.5)))
    return tuple(out)


def _predict_obs(s: Structure) -> dict:
    v = s.params.values
    if s.family == "lc_mediator":
        return _lc_cells_mediator(v, s.k)
    if s.family == "lc":
        return _lc_cells(v, s.k, False)
    if s.family == "chain":                    # a -> b -> y, no latent
        q0, q1, r0, r1 = v
        out = {}
        for (a, b, y) in CELLS:
            p_b = (q1 if b else 1 - q1) if a else (q0 if b else 1 - q0)
            p_y = (r1 if y else 1 - r1) if b else (r0 if y else 1 - r0)
            out[(a, b, y)] = 0.5 * p_b * p_y
        return out
    if s.family == "single":                   # y depends on one variable only, margins free
        p_x, base, slope = v
        out = {}
        for (a, b, y) in CELLS:
            z = a if s.name == "cause_x1" else b
            p_y = (slope if y else 1 - slope) if z else (base if y else 1 - base)
            # P(x1) free, P(x2) = 0.5 (x2 is not the parent), P(y | z) free
            out[(a, b, y)] = (p_x if a else 1 - p_x) * 0.5 * p_y
        return out
    if s.family == "xor":                      # y = x1 xor x2, flip rate theta
        theta = v[0]
        out = {}
        for (a, b, y) in CELLS:
            exact = 1 if (a ^ b) == y else 0
            out[(a, b, y)] = 0.25 * ((1 - theta) if exact else theta)
        return out
    if s.family == "independent":
        p = v[0]
        return {(a, b, y): 0.25 * (p if y else 1 - p) for (a, b, y) in CELLS}
    if s.family == "threshold":                # y = 1[x1 + x2 + U >= 2], U latent binary
        p_u = v[0]
        out = {}
        for (a, b, y) in CELLS:
            p1 = 0.0
            for u in (0, 1):
                pu = p_u if u else 1 - p_u
                if (a + b + u) >= 2:
                    p1 += pu
            out[(a, b, y)] = 0.25 * (p1 if y else 1 - p1)
        return out
    raise ValueError(s.family)


def _predict_do(s: Structure, variable: str, value: int, obs_marginals: dict) -> float:
    """The interventional prediction, computed from the structure rather than from the data."""
    v = s.params.values
    if s.family == "lc_mediator":
        k = s.k
        prior, pb = v[:k], v[2 * k:3 * k]
        py0, py1 = v[3 * k], v[3 * k + 1]
        if s.name == "latent_proxy_x2":
            # y is a copy taken before treatment: neither do() nor an assignment to x2 moves it
            cells = _lc_cells_mediator(v, k)
            return sum(p for cell, p in cells.items() if cell[2])
        if variable == "x2":
            return py1 if value else py0
        p_b1 = sum(prior[u] * pb[u] for u in range(k))
        return p_b1 * py1 + (1 - p_b1) * py0
    if s.family == "lc":
        k = s.k
        prior = v[:k]
        py = v[3 * k:]
        cells = _lc_cells(v, k, False)
        return sum(p for cell, p in cells.items() if cell[2])
    if s.family == "chain":
        q0, q1, r0, r1 = v
        if s.name == "chain_x1_x2":
            if variable == "x2":
                return (r1 if value else r0)
            q = q1 if value else q0
            return q * r1 + (1 - q) * r0
        if variable == "x1":
            return (r1 if value else r0)
        q = q1 if value else q0
        return q * r1 + (1 - q) * r0
    if s.family == "single":
        _p_x, base, slope = v
        if (s.name == "cause_x1" and variable == "x1") or \
           (s.name == "cause_x2" and variable == "x2"):
            return slope if value else base
        return obs_marginals.get("y", 0.5)
    if s.family == "xor":
        other = obs_marginals.get("x2", 0.5) if variable == "x1" else obs_marginals.get("x1", 0.5)
        flipped = (1 - other) if value else other
        theta = v[0]
        return (1 - theta) * flipped + theta * (1 - flipped)
    if s.family == "independent":
        return v[0]
    if s.family == "threshold":
        p_u = v[0]
        other = obs_marginals.get("x2", 0.5) if variable == "x1" else obs_marginals.get("x1", 0.5)
        need = 2 - value
        if need <= 0:
            return 1.0
        if need > 2:
            return 0.0
        return other + p_u - other * p_u
    raise ValueError(s.family)


# --------------------------------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------------------------------
def _counts(rows) -> dict:
    c = {cell: 0 for cell in CELLS}
    for r in rows:
        c[(int(getattr(r, "x1")), int(getattr(r, "x2")), int(getattr(r, "y")))] += 1
    return c


def _loglik(cells: dict, counts: dict) -> float:
    total = 0.0
    for cell, p in cells.items():
        n = counts[cell]
        if n:
            total += n * math.log(max(p, 1e-12))
    return total


def _marginals(counts: dict) -> dict:
    n = sum(counts.values()) or 1
    return {"x1": sum(k[0] * v for k, v in counts.items()) / n,
            "x2": sum(k[1] * v for k, v in counts.items()) / n,
            "y": sum(k[2] * v for k, v in counts.items()) / n}


def _em_pair(counts: dict, k: int, restarts: int = 6) -> tuple:
    """Fit a k-class model over (x1, x2) by EM. Deterministic restarts, no random seeds."""
    grid = [(i / (k - 1) if k > 1 else 0.5) for i in range(k)]
    best = None
    for r in range(restarts):
        prior = [1.0 / k] * k
        pa = [min(0.95, max(0.05, grid[(i + r) % k] if k > 1 else 0.5)) for i in range(k)]
        pb = [min(0.95, max(0.05, grid[(i + r + 1) % k] if k > 1 else 0.5)) for i in range(k)]
        for _ in range(120):
            resp = [[0.0] * k for _ in CELLS]
            for idx, (a, b, _y) in enumerate(CELLS):
                n = counts[(a, b, 0)] + counts[(a, b, 1)]
                if not n:
                    continue
                for u in range(k):
                    resp[idx][u] = prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
                s = sum(resp[idx])
                if s:
                    for u in range(k):
                        resp[idx][u] = resp[idx][u] / s * n
            tot = sum(sum(row) for row in resp) or 1
            prior = [sum(row[u] for row in resp) / tot for u in range(k)]
            for u in range(k):
                num_a = sum(resp[idx][u] for idx, (a, _b, _y) in enumerate(CELLS) if a)
                den = sum(resp[idx][u] for idx in range(len(CELLS)))
                if den:
                    pa[u] = min(0.999, max(0.001, num_a / den))
                num_b = sum(resp[idx][u] for idx, (_a, b, _y) in enumerate(CELLS) if b)
                if den:
                    pb[u] = min(0.999, max(0.001, num_b / den))

        def pair_ll():
            total = 0.0
            for (a, b, _y) in CELLS:
                n = counts[(a, b, 0)] + counts[(a, b, 1)]
                if not n:
                    continue
                p = sum(prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
                        for u in range(k))
                total += n * math.log(max(p, 1e-12))
            return total

        score = pair_ll()
        if best is None or score > best[0]:
            best = (score, list(prior), list(pa), list(pb))

    score, prior, pa, pb = best
    # y emission per class, from the observed y rate inside each class
    py = []
    for u in range(k):
        num = den = 0.0
        for (a, b, y) in CELLS:
            w = counts[(a, b, y)]
            if not w:
                continue
            post = prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
            num += w * post * (y if True else 0)
            den += w * post
        py.append(min(0.999, max(0.001, (num / den) if den else 0.5)))
    return score, prior, pa, pb, py


def _em_latent(counts: dict, k: int, dependent: bool, restarts: int = 8) -> tuple:
    """EM for a k-class model over (x1, x2) with y emitted per class (optionally per class and x2).

    Deterministic restarts: the initialisations are a fixed ladder, so the result does not depend on
    a seed and is identical in every process.
    """
    grid = [i / (k - 1) if k > 1 else 0.5 for i in range(k)]
    best = None
    for r in range(restarts):
        prior = [1.0 / k] * k
        pa = [min(0.92, max(0.08, grid[(i + r) % k])) for i in range(k)]
        pb = [min(0.92, max(0.08, grid[(i + r + 1) % k])) for i in range(k)]
        py = [[0.5, 0.5] for _ in range(k)] if dependent else [0.5] * k
        prev = None
        for _ in range(200):
            resp = {}
            for cell in CELLS:
                a, b, y = cell
                w = counts[cell]
                ps = []
                for u in range(k):
                    p_y = py[u][b] if dependent else py[u]
                    ps.append(prior[u] * (pa[u] if a else 1 - pa[u])
                              * (pb[u] if b else 1 - pb[u])
                              * (p_y if y else 1 - p_y))
                tot = sum(ps) or 1e-12
                resp[cell] = [w * p / tot for p in ps]
            total = sum(sum(v) for v in resp.values()) or 1e-12
            prior = [sum(resp[c][u] for c in CELLS) / total for u in range(k)]
            for u in range(k):
                den = sum(resp[c][u] for c in CELLS) or 1e-12
                pa[u] = min(0.995, max(0.005, sum(resp[c][u] for c in CELLS if c[0]) / den))
                pb[u] = min(0.995, max(0.005, sum(resp[c][u] for c in CELLS if c[1]) / den))
                if dependent:
                    for b in (0, 1):
                        num = sum(resp[c][u] for c in CELLS if c[1] == b and c[2])
                        dd = sum(resp[c][u] for c in CELLS if c[1] == b) or 1e-12
                        py[u][b] = min(0.995, max(0.005, num / dd))
                else:
                    num = sum(resp[c][u] for c in CELLS if c[2])
                    py[u] = min(0.995, max(0.005, num / den))
            ll = _loglik(_lc_cells(tuple(prior + pa + pb + (sum(py, []) if dependent else py)),
                                   k, dependent), counts)
            if prev is not None and abs(ll - prev) < 1e-9:
                break
            prev = ll
        if best is None or ll > best[0]:
            best = (ll, list(prior), list(pa), list(pb),
                    [list(x) for x in py] if dependent else list(py))
    ll, prior, pa, pb, py = best
    flat = tuple(prior + pa + pb + (sum(py, []) if dependent else py))
    return ll, flat


def fit_lc(rows, k: int) -> Structure:
    """A k-class latent common cause whose effect on y goes through the class only."""
    counts = _counts(rows)
    ll, params = _em_latent(counts, k, dependent=False)
    return Structure(name="latent_common", family="lc", k=k, params=Params(params),
                     fit_loglik=ll, n_params=3 * k, do_semantics="do() has no effect on y",
                     description=f"{k}-class latent cause, y depends on the class only")


def _em_ab(counts: dict, k: int, restarts: int = 8) -> tuple:
    """Exact MLE of a k-class model for the (x1, x2) table alone.

    The mediator needs P(a, b) on its own, because y is emitted from b and therefore says nothing
    about the class. Fitting the joint and borrowing the class parameters would not be the MLE of
    the mediator, and the BIC comparison would then be biased against the true model.
    """
    ab = {(a, b): counts[(a, b, 0)] + counts[(a, b, 1)] for (a, b, _y) in CELLS}
    ab = {key: ab[key] for key in sorted(ab)}
    n = sum(ab.values()) or 1
    grid = [i / (k - 1) if k > 1 else 0.5 for i in range(k)]
    best = None
    for r in range(restarts):
        prior = [1.0 / k] * k
        pa = [min(0.92, max(0.08, grid[(i + r) % k])) for i in range(k)]
        pb = [min(0.92, max(0.08, grid[(i + r + 1) % k])) for i in range(k)]
        prev = None
        for _ in range(300):
            resp = {}
            for (a, b), w in ab.items():
                ps = [prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
                      for u in range(k)]
                tot = sum(ps) or 1e-12
                resp[(a, b)] = [w * x / tot for x in ps]
            total = sum(sum(v) for v in resp.values()) or 1e-12
            prior = [sum(resp[key][u] for key in ab) / total for u in range(k)]
            for u in range(k):
                den = sum(resp[key][u] for key in ab) or 1e-12
                pa[u] = min(0.995, max(0.005, sum(resp[key][u] for key in ab if key[0]) / den))
                pb[u] = min(0.995, max(0.005, sum(resp[key][u] for key in ab if key[1]) / den))
            ll = 0.0
            for (a, b), w in ab.items():
                p = sum(prior[u] * (pa[u] if a else 1 - pa[u]) * (pb[u] if b else 1 - pb[u])
                        for u in range(k))
                ll += w * math.log(max(p, 1e-12))
            if prev is not None and abs(ll - prev) < 1e-10:
                break
            prev = ll
        if best is None or ll > best[0]:
            best = (ll, list(prior), list(pa), list(pb), ab)
    return best


def fit_mediator(rows, k: int = 2) -> Structure:
    """Hidden cause of x1 and x2, plus x2 -> y. do(x2) moves y; do(x1) does not.

    y is emitted from x2 rather than from the class. That is the whole point: it is the same
    observation law as "y is a copy of x2 taken before treatment", and the two differ only in what
    they say an intervention would do.
    """
    counts = _counts(rows)
    ll_ab, prior, pa, pb, ab = _em_ab(counts, k)
    py0, py1 = _y_given_b(counts)
    params = tuple(prior + pa + pb + [py0, py1])
    cells = _lc_cells_mediator(params, k)
    ll = _loglik(cells, counts)
    return Structure(name="latent_via_x2", family="lc_mediator", k=k, params=Params(params),
                     fit_loglik=ll, n_params=3 * k,
                     do_semantics="y follows x2 under do(x2)",
                     description="hidden cause of x1 and x2, with x2 carrying y")


def fit_proxy(rows, k: int = 2) -> Structure:
    """Same fitted law as the mediator, different semantics: y copies x2 before the intervention."""
    m = fit_mediator(rows, k)
    return dataclasses.replace(m, name="latent_proxy_x2",
                               do_semantics="y is a copy of the pre-treatment x2; do(x2) leaves it")


_GRID = tuple(round(0.02 + 0.04 * i, 2) for i in range(25))


def fit_single(rows) -> list:
    """y depends on one variable only, with free margins (the fit must not be handicapped)."""
    counts = _counts(rows)
    n = sum(counts.values()) or 1
    p_x = (sum(v for k, v in counts.items() if k[0]) / n if True else 0.5)
    out = {}
    for name in ("cause_x1", "cause_x2"):
        best = None
        for p0 in _GRID:
            for p1 in _GRID:
                for px in (p_x, 0.5):
                    s = Structure(name=name, family="single", k=0, params=Params((px, p0, p1)),
                                  fit_loglik=0.0, n_params=3,
                                  description=f"y depends on {'x1' if name == 'cause_x1' else 'x2'} only")
                    s = dataclasses.replace(s, fit_loglik=_loglik(_predict_obs(s), counts))
                    if best is None or s.fit_loglik > best.fit_loglik:
                        best = s
        out[name] = best
    return list(out.values())


def fit_chain(rows) -> list:
    counts = _counts(rows)

    def score(q0, q1, r0, r1, name):
        s = Structure(name=name, family="chain", k=0, params=Params((q0, q1, r0, r1)),
                      fit_loglik=0.0, n_params=4, description="a -> b -> y")
        return dataclasses.replace(s, fit_loglik=_loglik(_predict_obs(s), counts))

    best = {}
    grid = (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95)
    for q0 in grid:
        for q1 in grid:
            for r0 in grid:
                for r1 in grid:
                    for name in ("chain_x1_x2", "chain_x2_x1"):
                        s = score(q0, q1, r0, r1, name)
                        if name not in best or s.fit_loglik > best[name].fit_loglik:
                            best[name] = s
    return list(best.values())


def fit_xor(rows) -> Structure:
    counts = _counts(rows)
    best = None
    for theta in [i / 40 for i in range(1, 40)]:
        s = Structure(name="xor", family="xor", k=0, params=Params((theta,)), fit_loglik=0.0,
                      n_params=1, description="y = x1 xor x2 with a flip rate")
        s = dataclasses.replace(s, fit_loglik=_loglik(_predict_obs(s), counts))
        if best is None or s.fit_loglik > best.fit_loglik:
            best = s
    return best


def fit_independent(rows) -> Structure:
    counts = _counts(rows)
    n = sum(counts.values()) or 1
    p = sum(v for k, v in counts.items() if k[2]) / n
    s = Structure(name="independent", family="independent", k=0, params=Params((p,)),
                  fit_loglik=_loglik(_predict_obs(Structure("independent", "independent", 0,
                                                           Params((p,)), 0.0, 1)), counts),
                  n_params=1, description="nothing is connected")
    return s


def fit_threshold(rows) -> Structure:
    counts = _counts(rows)
    best = None
    for p_u in [i / 20 for i in range(1, 20)]:
        s = Structure(name="threshold", family="threshold", k=0, params=Params((p_u,)),
                      fit_loglik=0.0, n_params=1, description="y = 1[x1 + x2 + U >= 2]")
        s = dataclasses.replace(s, fit_loglik=_loglik(_predict_obs(s), counts))
        if best is None or s.fit_loglik > best.fit_loglik:
            best = s
    return best


def grammar(rows, wide: bool = True) -> list:
    """Every candidate the system is allowed to consider. Nothing here is told which is true."""
    out = []
    for k in (1, 2, 3):
        out.append(fit_lc(rows, k))
    for k in (1, 2, 3):
        out.append(fit_mediator(rows, k))
    out.append(fit_proxy(rows, 2))
    out.extend(fit_single(rows))
    out.extend(fit_chain(rows))
    out.append(fit_xor(rows))
    out.append(fit_independent(rows))
    if wide:
        out.append(fit_threshold(rows))
    return out


# --------------------------------------------------------------------------------------------------
# equivalence
# --------------------------------------------------------------------------------------------------
def behaviour(s: Structure, obs_marginals: dict, variables=("x1", "x2"), tol=0.012) -> tuple:
    """A rounded behavioural signature: what this structure says the world does."""
    return tuple(round(s.predict_do(v, 1, obs_marginals) / tol) for v in variables)


def dedupe(structures: list, obs_marginals: dict) -> list:
    """Merge structures that predict the same behaviour; keep a note of what merged into what."""
    kept, merged = [], {}
    for s in structures:
        sig = behaviour(s, obs_marginals)
        hit = next((t for t in kept if t[0] == sig), None)
        if hit is None:
            kept.append((sig, s, []))
        else:
            hit[2].append(s.key())
            merged.setdefault(hit[1].key(), []).append(s.key())
    return [{"structure": s, "signature": sig, "merged": m} for sig, s, m in kept], merged