"""alpha.88: the verifier was only ever as good as the model it was handed.

The first review of alpha.87 asked the obvious follow-up about the verifier's 1.0 detection rates:
were they a property of the verifier, or a property of the reference hypothesis being the declared
truth? This module measures it, and the measurement is the finding.

Against a reference that had to be *fitted* from a finite sample -- which is what an external audit
actually has -- the alpha.87 battery does one of two things, neither of which is "audit":

* at 120-200 reference rows it accuses the correct model, with a false positive rate of 0.875-1.0,
  because the reference's own estimation error is read as a discrepancy in the data;
* at 300-600 reference rows the fitted reference lands on a boundary parameter, a cell expectation
  falls below the thin-cell floor, and the battery reports ``VERIFIER_POWER_INSUFFICIENT`` -- it
  refuses, but for a reason that has nothing to do with the data.

So alpha.87's power numbers are an upper bound that holds when the reference is nearly exact, and
they may not be quoted as evidence about an independently estimated model. What this module adds is
not a statistical trick that rescues the number. It is a *resolution gate* on the audit itself: the
reference's predictive uncertainty is measured by bootstrap, and when the reference is too coarse to
support the test the audit returns ``REFERENCE_UNDERDETERMINED`` instead of a verdict. An audit that
cannot tell is not allowed to accuse.
"""
from __future__ import annotations

import statistics

from . import infer87, space87 as sp, verify87

ALPHA = verify87.ALPHA
BOOTSTRAP = 24
RESOLUTION = 0.05                    # a reference known only to +-0.025 per cell can still audit
REFERENCE_UNDERDETERMINED = "REFERENCE_UNDERDETERMINED"
DEFAULT_REF_SIZES = (120, 200, 300, 600, 1200)


# --------------------------------------------------------------------------------------------------
# a reference that had to be estimated
# --------------------------------------------------------------------------------------------------
def refit_reference(truth_cells: dict, n_ref: int, tag: str = "refit") -> tuple:
    """Fit the reference on its own fresh sample. This is the audit's real starting point."""
    rows = verify87.sample_cells(truth_cells, n_ref, "truth", tag, n_ref)
    return verify87._structure_from(truth_cells, rows), rows


def _resample(rows: list, seed: int) -> list:
    """Deterministic bootstrap resample: no ``random`` module, no ``hash()``."""
    n = len(rows)
    state = seed
    out = []
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
        out.append(rows[min(int((state >> 11) / float(2 ** 53) * n), n - 1)])
    return out


def reference_uncertainty(ref_rows: list, truth_cells: dict, rounds: int = BOOTSTRAP) -> dict:
    """Per-cell standard deviation of the reference's predicted table, by bootstrap refits."""
    preds = {cell: [] for cell in sp.CELLS}
    base = sp.stable_seed("bootstrap", len(ref_rows), rounds)
    for b in range(rounds):
        s = verify87._structure_from(truth_cells, _resample(ref_rows, base + b))
        table = s.predict_obs()
        for cell in sp.CELLS:
            preds[cell].append(table[cell])
    return {cell: statistics.pstdev(preds[cell]) for cell in sp.CELLS}


# --------------------------------------------------------------------------------------------------
# the audit, with the reference's resolution taken into account
# --------------------------------------------------------------------------------------------------
def verdict_with_reference(rows: list, ref, cell_sd: dict,
                           resolution: float = RESOLUTION) -> dict:
    """alpha.87's battery, preceded by the question it never asked: can this reference audit at all?

    The naive verdict is always computed and always reported, so nothing is hidden. What changes is
    that a coarse reference no longer produces a FAIL: it produces "no verdict", which is the honest
    answer when the reference's own uncertainty is comparable to the effect being audited.
    """
    naive = verify87.audit(rows, ref)
    worst = max(cell_sd.values()) if cell_sd else 0.0
    if 2 * worst > resolution:
        return {"verdict": REFERENCE_UNDERDETERMINED, "naive_verdict": naive["verdict"],
                "naive_rejected_by": naive["rejected_by"], "reference_sd_max": worst,
                "resolution": resolution,
                "why": "the reference's own predictive uncertainty is larger than the resolution "
                       "the test needs; refusing rather than accusing"}
    return {"verdict": naive["verdict"], "naive_verdict": naive["verdict"],
            "naive_rejected_by": naive["rejected_by"], "reference_sd_max": worst,
            "resolution": resolution, "why": "the reference is precise enough to audit with"}


# --------------------------------------------------------------------------------------------------
# power, measured against a reference that had to be fitted
# --------------------------------------------------------------------------------------------------
def _rates(verdicts: list) -> dict:
    n = len(verdicts) or 1
    return {"fail": sum(1 for v in verdicts if v == verify87.FAIL) / n,
            "pass": sum(1 for v in verdicts if v == verify87.PASS) / n,
            "no_verdict": sum(1 for v in verdicts if v == REFERENCE_UNDERDETERMINED) / n,
            "insufficient": sum(1 for v in verdicts if v == verify87.POWER_INSUFFICIENT) / n}


def power_study_reference_aware(truth_cells: dict, n: int = 600, n_ref: int = 600,
                                rounds: int = BOOTSTRAP,
                                seeds=(101, 202, 303, 404, 505, 606, 707, 808)) -> dict:
    ref, ref_rows = refit_reference(truth_cells, n_ref)
    sd = reference_uncertainty(ref_rows, truth_cells, rounds=rounds)

    truth_runs = [verify87.sample_cells(truth_cells, n, "truth", s) for s in seeds]
    naive = _rates([verify87.audit(r, ref)["verdict"] for r in truth_runs])
    aware = _rates([verdict_with_reference(r, ref, sd)["verdict"] for r in truth_runs])

    table = {}
    for name, (make, strengths) in verify87.ADVERSARIES.items():
        rows_out = {}
        for k in strengths:
            adv_cells = make(truth_cells, k)
            nv, av = [], []
            for s in seeds:
                if name == "time_shift":
                    rows = (verify87.sample_cells(truth_cells, n // 2, "adv", name, k, s)
                            + verify87.sample_cells(adv_cells, n - n // 2, "adv", name, k, s))
                else:
                    rows = verify87.sample_cells(adv_cells, n, "adv", name, k, s)
                nv.append(verify87.audit(rows, ref)["verdict"])
                av.append(verdict_with_reference(rows, ref, sd)["verdict"])
            rows_out[f"{k:g}"] = {"naive": _rates(nv), "aware": _rates(av)}
        table[name] = rows_out
    return {"n": n, "n_ref": n_ref, "bootstrap_rounds": rounds, "reference": ref.key(),
            "reference_sd_max": round(max(sd.values()), 5), "resolution": RESOLUTION,
            "truth_naive": naive, "truth_aware": aware, "detection": table,
            "false_accusation_naive": naive["fail"], "false_accusation_aware": aware["fail"],
            "note": "the naive column is alpha.87's battery applied to a fitted reference; the aware "
                    "column is the same battery preceded by the reference-resolution check"}


def reference_sensitivity(truth_cells: dict, n: int = 600, rounds: int = 12,
                          sizes=DEFAULT_REF_SIZES,
                          seeds=(101, 202, 303, 404, 505, 606, 707, 808)) -> dict:
    """How much of the verifier's behaviour depends on the reference being nearly exact.

    The 1200-row row is the only one where the reference is precise enough to audit with; every
    smaller row shows either a false accusation or a self-inflicted refusal. That table is the
    answer to the review question, and it is published as a table rather than a sentence.
    """
    out = {}
    for n_ref in sizes:
        ref, ref_rows = refit_reference(truth_cells, n_ref)
        sd = reference_uncertainty(ref_rows, truth_cells, rounds=rounds)
        truth_naive, truth_aware = [], []
        for s in seeds:
            rows = verify87.sample_cells(truth_cells, n, "truth", s)
            truth_naive.append(verify87.audit(rows, ref)["verdict"])
            truth_aware.append(verdict_with_reference(rows, ref, sd)["verdict"])
        xor_cells = verify87._xor_basis(truth_cells, 0.25)
        det_naive, det_aware = [], []
        for s in seeds:
            rows = verify87.sample_cells(xor_cells, n, "adv", "xor_symmetry", 0.25, s)
            det_naive.append(verify87.audit(rows, ref)["verdict"])
            det_aware.append(verdict_with_reference(rows, ref, sd)["verdict"])
        out[str(n_ref)] = {"reference": ref.key(),
                           "reference_sd_max": round(max(sd.values()), 5),
                           "truth_naive": _rates(truth_naive),
                           "truth_aware": _rates(truth_aware),
                           "xor_naive": _rates(det_naive),
                           "xor_aware": _rates(det_aware)}
    return out