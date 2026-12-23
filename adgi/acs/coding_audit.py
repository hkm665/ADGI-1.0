"""Is "instance reuse wins" a fact about the data, or a fact about our price list?

The review's objection is sharp: the 1-bit flag fixed a real pricing bug, but 1 bit is an
experimental convention, not a proved universal description length. If the conclusion flips when a
defensible alternative pricing is used, then what was established is *coding sensitivity*, not
structure discovery. So the price list is treated as a variable in its own right.
"""
from __future__ import annotations

import math

from .rawdata import Dataset
from .structure import Structure, candidates, encode as encode_default, synthetic_pair

PARAM_SCHEMES = {
    "one_bit_per_label": 1.0,
    "two_bits_per_label": 2.0,
    "three_bits_per_label": 3.0,
    "log2_capacity": "log2_capacity",   # deliberately over-priced: a label is not an instance id
}
REUSE_FLAG_COSTS = (1.0, 2.0, 3.0, 4.0)
EPS = 0.02


def _param_bits(structure: Structure, scheme: str, capacity: int) -> float:
    spec = PARAM_SCHEMES[scheme]
    per = math.log2(max(2, capacity)) if spec == "log2_capacity" else float(spec)
    return structure.free_parameters * per


def encode(dataset: Dataset, structure: Structure, *, param_scheme: str = "one_bit_per_label",
           reuse_flag_bits: float = 1.0) -> dict:
    """Mirror of ``structure.encode`` with the two contested prices exposed."""
    labels_by_key: dict = {}
    for (key, label) in structure.table:
        labels_by_key.setdefault(key, []).append(label)
    seen: dict = {}
    data_bits = 0.0
    for obs in dataset.observations:
        from .structure import _key
        key = _key(obs, structure.uses_parity, structure.split_cell)
        if obs.instance_id in seen:
            if structure.uses_reuse:
                data_bits += math.log2(max(len(seen), 1))
            else:
                data_bits += math.log2(dataset.instance_capacity)
        else:
            data_bits += math.log2(dataset.instance_capacity)
        prior = labels_by_key.get(key, [0, 1])
        p_true = (prior.count(obs.label) + 0.5) / (len(prior) + 1.0)
        if structure.uses_reuse and obs.instance_id in seen:
            previous = seen[obs.instance_id]
            p_true = (1 - EPS) if previous == obs.label else EPS
        data_bits += -math.log2(max(p_true, 1e-12))
        seen.setdefault(obs.instance_id, obs.label)
    structure_bits = (math.log2(8)
                      + _param_bits(structure, param_scheme, dataset.instance_capacity)
                      + (reuse_flag_bits if structure.uses_reuse else 0.0)
                      + (1.0 if structure.uses_parity else 0.0))
    return {"structure_bits": structure_bits, "data_bits": data_bits,
            "total_bits": structure_bits + data_bits}


def best(dataset: Dataset, *, param_scheme: str = "one_bit_per_label",
         reuse_flag_bits: float = 1.0, pool=None) -> dict:
    pool = pool if pool is not None else candidates(dataset)
    scored = [{"kind": s.kind, "uses_reuse": s.uses_reuse, "uses_parity": s.uses_parity,
               "split_cell": s.split_cell,
               **encode(dataset, s, param_scheme=param_scheme, reuse_flag_bits=reuse_flag_bits)}
              for s in pool]
    scored.sort(key=lambda r: r["total_bits"])
    return {"best": scored[0], "all": scored}


def default_matches_reference() -> dict:
    """The mirror must reproduce the shipped encoder exactly, or the sweep proves nothing."""
    a, b = synthetic_pair()
    worst = 0.0
    for dataset in (a, b):
        for structure in candidates(dataset):
            ref = encode_default(dataset, structure)
            mine = encode(dataset, structure)
            worst = max(worst, abs(ref["total_bits"] - mine["total_bits"]))
    return {"max_abs_difference_bits": worst, "matches": worst < 1e-9}


def separation(dataset_a: Dataset, dataset_b: Dataset, *, param_scheme: str,
               reuse_flag_bits: float) -> dict:
    """G1's quantity under a given price list: same counts, different identity, how many bits apart."""
    a = best(dataset_a, param_scheme=param_scheme, reuse_flag_bits=reuse_flag_bits)
    b = best(dataset_b, param_scheme=param_scheme, reuse_flag_bits=reuse_flag_bits)
    return {"bits_a": a["best"]["total_bits"], "bits_b": b["best"]["total_bits"],
            "separation_bits": a["best"]["total_bits"] - b["best"]["total_bits"],
            "winner_b": b["best"]["kind"], "winner_a": a["best"]["kind"]}


def split_pays(*, param_scheme: str) -> dict:
    """G2's quantity under a given price list: does the local parity split beat the flat table?"""
    from .rawdata import Dataset as D, Observation
    rows = [Observation(0, (0, 0), 1, 0, (0,)), Observation(1, (0, 1), 1, 1, (1,))]
    rows += [Observation(10 + j, (1, 1), j % 2, 2 + j, (j % 2,)) for j in range(8)]
    dataset = D(rows)
    best_split = min((encode(dataset, s, param_scheme=param_scheme) for s in candidates(dataset)
                      if s.uses_parity), key=lambda r: r["total_bits"])
    best_flat = min((encode(dataset, s, param_scheme=param_scheme) for s in candidates(dataset)
                     if not s.uses_parity), key=lambda r: r["total_bits"])
    return {"split_bits": best_split["total_bits"], "flat_bits": best_flat["total_bits"],
            "gain_bits": best_flat["total_bits"] - best_split["total_bits"],
            "pays": best_flat["total_bits"] > best_split["total_bits"] + 1e-9}


def critical_label_price(lo: float = 0.5, hi: float = 8.0) -> dict:
    """The largest per-label price at which the local split still pays. Bisection, not opinion."""
    def pays(price: float) -> bool:
        _orig = PARAM_SCHEMES["__probe__"] if "__probe__" in PARAM_SCHEMES else None
        PARAM_SCHEMES["__probe__"] = price
        try:
            return split_pays(param_scheme="__probe__")["pays"]
        finally:
            if _orig is None:
                PARAM_SCHEMES.pop("__probe__", None)
            else:
                PARAM_SCHEMES["__probe__"] = _orig
    if not pays(lo):
        return {"critical_price": None, "pays_at_low": False}
    for _ in range(60):
        mid = (lo + hi) / 2
        if pays(mid):
            lo = mid
        else:
            hi = mid
    return {"critical_price": lo, "pays_at_low": True}


def critical_reuse_flag(lo: float = 0.5, hi: float = 12.0) -> dict:
    """The largest flag price at which two-identical-instances still separates from one-instance-twice."""
    a, b = synthetic_pair()
    def separates(flag: float) -> bool:
        return separation(a, b, param_scheme="one_bit_per_label",
                          reuse_flag_bits=flag)["separation_bits"] > 1e-9
    if not separates(lo):
        return {"critical_flag": None}
    for _ in range(60):
        mid = (lo + hi) / 2
        if separates(mid):
            lo = mid
        else:
            hi = mid
    return {"critical_flag": lo}


def sweep() -> dict:
    """The audit the review asked for: vary both contested prices, see what survives."""
    a, b = synthetic_pair()
    rows = []
    for scheme in PARAM_SCHEMES:
        for flag in REUSE_FLAG_COSTS:
            sep = separation(a, b, param_scheme=scheme, reuse_flag_bits=flag)
            rows.append({"param_scheme": scheme, "reuse_flag_bits": flag,
                         **sep, "split": split_pays(param_scheme=scheme)["pays"],
                         "g1_holds": sep["separation_bits"] > 1e-9,
                         "reuse_wins": sep["winner_b"] == "instance_reuse"})
    by_flag = {}
    for row in rows:
        by_flag.setdefault(row["reuse_flag_bits"], []).append(row["separation_bits"])
    critical = [flag for flag in REUSE_FLAG_COSTS
                if all(r["separation_bits"] <= 1e-9 for r in rows if r["reuse_flag_bits"] == flag)]
    label_bound = critical_label_price()
    flag_bound = critical_reuse_flag()
    return {"rows": rows, "margin_by_flag": by_flag,
            "first_flag_cost_where_g1_fails": min(critical) if critical else None,
            "g2_holds_under_all_param_schemes": all(r["split"] for r in rows
                                                    if r["reuse_flag_bits"] == 1.0),
            "critical_label_price_bits": label_bound["critical_price"],
            "critical_reuse_flag_bits": flag_bound["critical_flag"],
            "g2_by_scheme": {s: split_pays(param_scheme=s) for s in PARAM_SCHEMES
                             if s != "__probe__"},
            "reference": default_matches_reference()}
