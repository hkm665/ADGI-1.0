"""alpha.88: the verifier inside the decision, and a table test that knows when it has no degrees.

Two changes from alpha.87's inference, both forced by the review.

**Parameter counts.** The grammar's latent families get the corrected counts (``space88``). That has
an awkward consequence which alpha.87 could not have: with the correction, a two-class mediator spans
seven parameters on a seven-degree-of-freedom table, so ``df = 7 - n_params`` is zero and the
eight-cell chi-square is *undefined*, not "reject". alpha.87 hid this behind ``max(1, df)``, which
turned an undefined test into an arbitrarily strict one. Here an undefined test is skipped and said
to be skipped, and the structure is judged by BIC and by its interventional predictions only.

**Held-out audit.** A survivor must still fit data it was not fitted on: refit the family on half the
rows, audit the other half with the seven-test battery, and drop the survivor if it fails.

This is what closes the review's third and sixth objections, which were the same objection twice: the
battery existed, and the inference did not use it.
"""
from __future__ import annotations

import math

from . import infer87, space88, space87 as sp, verify87

IDENTIFIED = infer87.IDENTIFIED
UNDERDETERMINED = infer87.UNDERDETERMINED
MODEL_INCOMPLETE = infer87.MODEL_INCOMPLETE
CONTRADICTED = infer87.CONTRADICTED
INSUFFICIENT_EVIDENCE = infer87.INSUFFICIENT_EVIDENCE
STATES = infer87.STATES

ALPHA = infer87.ALPHA
BIC_GAP = infer87.BIC_GAP
MIN_ROWS = infer87.MIN_ROWS
DO_Z = infer87.DO_Z


def heldout_audit(rows, structure, min_half: int = 120) -> dict:
    n = len(rows)
    half = n // 2
    if half < min_half:
        return {"refuted": False, "verdict": "UNVERIFIED", "why": "halves too small to audit"}
    train, test = rows[:half], rows[half:]
    ref = space88.refit_family(train, structure)
    out = verify87.audit(test, ref)
    return {"refuted": out["verdict"] == verify87.FAIL, "verdict": out["verdict"],
            "rejected_by": out["rejected_by"], "reference": ref.key(), "n_test": len(test)}


def admissibility_probe() -> dict:
    """Behavioural probe for G11: a df=0 structure must be named, not given a p-value."""
    from . import attrib88
    rows = []
    for i in range(400):
        x1 = i & 1
        x2 = (i >> 1) & 1
        rows.append(attrib88.UnitRow(i, x1, x2, x1 ^ x2, None))
    counts = sp._counts(rows)
    structures = [s for s in space88.grammar(rows, True)]
    sat = [s for s in structures if len(sp.CELLS) - 1 - s.n_params < 1]
    if not sat:
        return {"df_zero_is_untestable": False, "df_zero_has_no_p": False,
                "why": "no untestable structure in the grammar"}
    kept, _, rejected, untestable = admissible(structures, rows, counts)
    keys = {s.key() for s in sat}
    return {"df_zero_is_untestable": all(k in untestable or (k in rejected and "bic" in rejected[k])
                                         for k in keys),
            "df_zero_has_no_p": all("p=" not in str(untestable.get(k, ""))
                                    and "p=" not in str(rejected.get(k, "")) for k in keys),
            "n_untestable": len(untestable), "n_kept": len(kept),
            "df_zero_keys": sorted(keys)}


def _bic(s, n) -> float:
    return -2 * s.fit_loglik + s.n_params * math.log(max(n, 2))


def admissible(structures, rows, counts) -> tuple:
    """BIC, then the eight-cell test -- but only where the table has degrees of freedom left."""
    if not structures:
        return [], 0.0, {}, {}
    n = len(rows)
    scored = [(_bic(s, n), s) for s in structures]
    best = min(b for b, _ in scored)
    kept, rejected, untestable = [], {}, {}
    for b, s in scored:
        if b - best > BIC_GAP:
            rejected[s.key()] = f"bic {b - best:.1f} > {BIC_GAP}"
            continue
        df = len(sp.CELLS) - 1 - s.n_params
        if df < 1:
            untestable[s.key()] = {"n_params": s.n_params, "df": df,
                                   "why": "no degrees of freedom left on an eight-cell table"}
            kept.append(s)
            continue
        t = infer87.table_test(s, counts)
        if t["p"] < ALPHA:
            rejected[s.key()] = f"table chi2 p={t['p']:.2g}, worst cell z={t['worst_cell_z']:.1f}"
            continue
        kept.append(s)
    return kept, best, rejected, untestable


def _dedupe_and_name(kept, rows, admissible_before, evidence, note_prefix=""):
    if not kept:
        return infer87.Verdict(CONTRADICTED, [], admissible_before, evidence,
                               note_prefix + "no structure survives; the observations are refuted "
                               "rather than unresolved")
    if len(kept) == 1:
        return infer87.Verdict(IDENTIFIED, kept, admissible_before, evidence,
                               note_prefix + f"exactly one structure survives: {kept[0].key()}")
    marg = sp._marginals(sp._counts(rows))
    buckets, _merged = sp.dedupe(kept, marg)
    reps = [b["structure"] for b in buckets]
    evidence["behavioural_classes"] = [[b["structure"].key()] + b["merged"] for b in buckets]
    evidence["structures_surviving"] = [s.key() for s in kept]
    if len(reps) == 1:
        return infer87.Verdict(UNDERDETERMINED, reps, admissible_before, evidence,
                               note_prefix + f"{len(kept)} structures survive and predict the same "
                               f"thing for every authorised experiment; only the behaviour is "
                               f"identified")
    return infer87.Verdict(UNDERDETERMINED, reps, admissible_before, evidence,
                           note_prefix + f"{len(kept)} structures in {len(reps)} behavioural classes "
                           f"survive")


def infer(rows, measured: dict | None = None, wide: bool = True) -> infer87.Verdict:
    measured = measured or {}
    counts = sp._counts(rows)
    n = len(rows)
    structures = space88.grammar(rows, wide=wide)
    if n < MIN_ROWS:
        return infer87.Verdict(INSUFFICIENT_EVIDENCE, [], structures,
                               {"n": n, "min_rows": MIN_ROWS},
                               "the sample cannot separate these structures; refusing to choose")

    adm, best, rejected, untestable = admissible(structures, rows, counts)
    if not adm:
        return infer87.Verdict(MODEL_INCOMPLETE, [], [], {"bic_best": best, "rejected": rejected},
                               "every structure in the grammar is rejected by the observations")

    marg = sp._marginals(counts)
    residuals = {s.key(): max(abs(counts[cell] - n * s.predict_obs()[cell]) for cell in sp.CELLS) / n
                 for s in adm}
    survivors, killed = [], {}
    for s in adm:
        why = []
        for (variable, value), m in measured.items():
            pred = s.predict_do(variable, value, marg)
            model_se = math.sqrt(max(pred * (1 - pred), 1e-9) / max(n, 1)) + residuals[s.key()]
            se = math.sqrt(m["se"] ** 2 + model_se ** 2)
            z = abs(pred - m["p"]) / max(se, 1e-9)
            if z > DO_Z:
                why.append(f"do({variable}={value}): pred {pred:.3f} vs measured {m['p']:.3f}, "
                           f"z={z:.1f}")
        if why:
            killed[s.key()] = why
        else:
            survivors.append(s)

    evidence = {"n": n, "bic_best": best, "admissible": [s.key() for s in adm],
                "rejected_by_observation": rejected, "untestable_by_table": untestable,
                "rejected_by_intervention": killed,
                "measured": {f"do({k[0]}={k[1]})": round(v["p"], 4) for k, v in measured.items()},
                "observational_residual": {k: round(v, 4) for k, v in residuals.items()}}

    if not survivors:
        return infer87.Verdict(CONTRADICTED, [], adm, evidence,
                               "the observations are explained, but every explanation is refuted by "
                               "the interventions -- the evidence is inconsistent, not merely "
                               "incomplete")

    kept, refuted = [], {}
    for s in survivors:
        check = heldout_audit(rows, s)
        (refuted.__setitem__(s.key(), check) if check["refuted"] else kept.append(s))
    evidence["heldout"] = {"ran": True, "refuted": refuted, "kept": [s.key() for s in kept],
                           "n_half": n // 2}
    if not kept:
        return infer87.Verdict(MODEL_INCOMPLETE, [], adm, evidence,
                               "every survivor was refuted by the held-out audit: the grammar could "
                               "fit the sample it was shown, but nothing in it generalises to the "
                               "other half -- a missing model, not a contradiction")
    return _dedupe_and_name(kept, rows, adm, evidence)