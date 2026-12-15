"""alpha.88: the free-parameter count that alpha.87 got wrong.

The review's second objection was arithmetic, and it was right. ``fit_lc`` recorded ``n_params = 3k``
for a k-class latent model that also estimates one outcome emission per class, and ``fit_mediator``
recorded ``3k`` for a model that estimates two outcome probabilities on top of the 3k-1 free
class parameters. The counts are corrected here, and nothing else about the fits changes:

* ``lc``: prior (k-1 free) + pa (k) + pb (k) + py (k) = 4k - 1
* ``lc_mediator`` / ``lc_proxy``: prior (k-1) + pa (k) + pb (k) + py0, py1 = 3k + 1

BIC penalises each extra parameter by ln(n) ~ 6.4 at n=600, so a one- or two-parameter undercount is
not cosmetic: it is a systematic tilt toward the latent families, which are exactly the families that
appear in the surviving sets of alpha.87's A/B/C tasks. The corrected grammar is used everywhere in
alpha.88, and the change in the surviving sets is reported rather than smoothed over.
"""
from __future__ import annotations

import dataclasses

from . import space87 as sp


def corrected(s: sp.Structure) -> sp.Structure:
    """The same fit, with the parameter count the fit actually spends."""
    if s.family == "lc":
        return dataclasses.replace(s, n_params=4 * s.k - 1)
    if s.family == "lc_mediator":
        return dataclasses.replace(s, n_params=3 * s.k + 1)
    return s


def grammar(rows, wide: bool = True) -> list:
    """``space87.grammar`` with the latent families' parameter counts corrected."""
    return [corrected(s) for s in sp.grammar(rows, wide=wide)]


def refit_family(rows, structure: sp.Structure) -> sp.Structure:
    """Refit a structure's own family on new data. Used for the held-out audit, not for ranking."""
    fam, name, k = structure.family, structure.name, structure.k
    if fam == "lc":
        return corrected(sp.fit_lc(rows, max(k, 1)))
    if fam == "lc_mediator":
        base = sp.fit_mediator(rows, max(k, 1))
        return corrected(dataclasses.replace(base, name=name))
    if fam == "single":
        return next(s for s in sp.fit_single(rows) if s.name == name)
    if fam == "chain":
        return next(s for s in sp.fit_chain(rows) if s.name == name)
    if fam == "xor":
        return sp.fit_xor(rows)
    if fam == "independent":
        return sp.fit_independent(rows)
    if fam == "threshold":
        return sp.fit_threshold(rows)
    raise ValueError(fam)