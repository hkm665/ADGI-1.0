"""Structure candidates and one encoder, so that "compression" means bits and nothing else.

The rule the review imposes is that compression must be two-part: ``L(M) + L(D | M)``. The first
term is the description length of the structure itself, the second is what it costs to describe the
data given that structure. Only the sum may be compared, because either term alone can be gamed --
a structure with a parameter per row explains everything and describes nothing.

What the encoder is allowed to see is the instance-level record: identity, attributes, order. That
is what makes it able to tell "two different objects, each seen once" from "one object seen twice".
A posterior over cell tables cannot tell them apart, and no amount of extra data will help, because
at the cell-table level the two datasets *are* the same dataset.

Candidates, all of them fitted to the same data and priced by the same encoder:

* ``Constant``          -- one label everywhere. The null structure.
* ``CellTable``         -- a label per (frame, subject) cell.
* ``FeatureSplit``      -- a label per (cell, parity). The structure the 0.4 environment needed
                           and could not express.
* ``InstanceReuse``     -- a cell table plus the claim "a repeated instance repeats its label".
                           This is the candidate that can only pay when identity was retained.

Reuse is deliberately priced, not assumed: it has to beat the table it extends by more than the
extra structure costs, and merging two *different* objects into one cannot produce a saving,
because the instance id is still paid for on first sight.
"""
from __future__ import annotations

import dataclasses
import itertools
import math

from .rawdata import Dataset, Observation, require_identity

EPS = 0.02


@dataclasses.dataclass(frozen=True)
class Structure:
    kind: str
    table: tuple                     # ((key, label), ...) sorted
    uses_parity: bool = False
    uses_reuse: bool = False
    split_cell: tuple | None = None  # parity inside this cell only, when set

    @property
    def free_parameters(self) -> int:
        # The reuse claim is a modelling flag, not a parameter with a value in the instance
        # alphabet, so it is priced as one bit rather than as log2(capacity). Pricing it as a
        # parameter made the flag cost exactly what the repeat saved, which is an artefact of the
        # alphabet size, not a fact about structure.
        return len(self.table)


def _key(obs: Observation, uses_parity: bool, split_cell: tuple | None = None):
    if split_cell is not None:
        return (obs.cell, obs.attrs[0]) if obs.cell == split_cell else obs.cell
    return (obs.cell, obs.attrs[0]) if uses_parity else obs.cell


def _lookup(structure: Structure) -> dict:
    return dict(structure.table)


def encode(dataset: Dataset, structure: Structure) -> dict:
    """Two-part code length in bits: structure first, then the data given the structure."""
    require_identity(dataset)
    table = _lookup(structure)
    labels_by_key: dict = {}
    for (key, label) in structure.table:
        labels_by_key.setdefault(key, []).append(label)

    seen: dict = {}
    data_bits = 0.0
    repeats = 0
    for obs in dataset.observations:
        key = _key(obs, structure.uses_parity, structure.split_cell)
        # --- identity term: paid once per instance, and only priced once
        if obs.instance_id in seen:
            repeats += 1
            if structure.uses_reuse:
                data_bits += math.log2(max(len(seen), 1))      # which earlier instance
            else:
                data_bits += math.log2(dataset.instance_capacity)
        else:
            data_bits += math.log2(dataset.instance_capacity)
        # --- label term under the structure
        prior = labels_by_key.get(key, [0, 1])
        p_true = (prior.count(obs.label) + 0.5) / (len(prior) + 1.0)
        if structure.uses_reuse and obs.instance_id in seen:
            previous = seen[obs.instance_id]
            p_true = (1 - EPS) if previous == obs.label else EPS
        data_bits += -math.log2(max(p_true, 1e-12))
        seen.setdefault(obs.instance_id, obs.label)

    # --- structure term: a code over the candidate family, plus one payload per parameter
    family = 8
    # A parameter here is a binary label, so it costs one bit -- not log2(capacity), which is the
    # price of an instance id. Pricing labels at the id rate made an eight-cell table cost 35 bits,
    # so no split could ever pay for itself and the structure learner was silent by construction.
    structure_bits = (math.log2(family)
                      + structure.free_parameters * 1.0
                      + (1.0 if structure.uses_reuse else 0.0)
                      + (1.0 if structure.uses_parity else 0.0))
    return {"structure_bits": structure_bits, "data_bits": data_bits,
            "total_bits": structure_bits + data_bits,
            "repeats_used": repeats if structure.uses_reuse else 0}


def candidates(dataset: Dataset) -> list[Structure]:
    """Every candidate is fitted to this data; the encoder decides, not the caller."""
    cells = sorted({o.cell for o in dataset.observations}) or [(0, 0)]
    parities = sorted({o.attrs[0] for o in dataset.observations}) or [0]

    def majority(keys, use_parity: bool) -> tuple:
        rows = []
        for key in keys:
            subset = [o for o in dataset.observations if _key(o, use_parity) == key]
            label = 1 if sum(o.label for o in subset) * 2 >= len(subset) else 0
            rows.append((key, label))
        return tuple(sorted(rows, key=repr))

    out = [
        Structure("constant", tuple(sorted({(c, 1) for c in cells}, key=repr))),
        Structure("cell_table", majority(cells, False)),
        Structure("feature_split", majority([(c, p) for c in cells for p in parities], True),
                  uses_parity=True),
        Structure("instance_reuse", majority(cells, False), uses_reuse=True),
    ]
    # Parity inside one cell only. The global split has to pay four extra labels; if parity
    # matters in one cell and nowhere else, the global candidate loses on the other three and the
    # local one is the only form that can win. This is the candidate the 0.4 environment needed.
    for cell in cells:
        base = dict(majority(cells, False))
        rows = []
        for key, label in base.items():
            rows.append((key, label))
        for parity in parities:
            subset = [o for o in dataset.observations
                      if o.cell == cell and o.attrs[0] == parity]
            if subset:
                label = 1 if sum(o.label for o in subset) * 2 >= len(subset) else 0
            else:
                label = base.get(cell, 0)
            rows.append(((cell, parity), label))
        out.append(Structure(f"partial_split_{cell[0]}{cell[1]}", tuple(sorted(rows, key=repr)),
                             uses_parity=True, split_cell=cell))
    # de-duplicate identical codings, keeping the simpler name first
    seen, unique = set(), []
    for structure in out:
        sig = (structure.table, structure.uses_parity, structure.uses_reuse, structure.split_cell)
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(structure)
    return unique


def best_structure(dataset: Dataset, pool: list[Structure] | None = None) -> dict:
    """The candidate with the shortest legal total code. Ties are reported, not broken silently."""
    pool = pool if pool is not None else candidates(dataset)
    scored = []
    for structure in pool:
        cost = encode(dataset, structure)
        scored.append({"kind": structure.kind, "uses_parity": structure.uses_parity,
                       "uses_reuse": structure.uses_reuse, "table": structure.table,
                       "split_cell": structure.split_cell, **cost})
    scored.sort(key=lambda s: s["total_bits"])
    best = scored[0]
    ties = [s["kind"] for s in scored if abs(s["total_bits"] - best["total_bits"]) < 1e-9]
    return {"best": best, "ties": ties, "all": scored,
            "best_bits": best["total_bits"]}


def compression_bits(dataset: Dataset) -> float:
    """The scalar the signal reports: the shortest total code length, in bits."""
    return best_structure(dataset)["best_bits"]


def structure_report(dataset: Dataset) -> dict:
    """What was found, not just how many bits it cost."""
    result = best_structure(dataset)
    return {"bits": round(result["best_bits"], 6),
            "kind": result["best"]["kind"],
            "ties": result["ties"],
            "uses_reuse": result["best"]["uses_reuse"],
            "uses_parity": result["best"]["uses_parity"],
            "structure_bits": round(result["best"]["structure_bits"], 6),
            "data_bits": round(result["best"]["data_bits"], 6),
            "table": dict(result["best"]["table"])}


def synthetic_pair(capacity: int = 20) -> tuple[Dataset, Dataset]:
    """The discriminating pair from the review: same counts, different structure.

    A: two distinct instances, one observation each, same cell and label.
    B: one instance, observed twice, same cell and label.

    ``cell_label_counts`` is identical in both. Only the identity term can separate them.
    """
    cell = (0, 0)
    a = Dataset([Observation(0, cell, 1, 0, (0,)), Observation(1, cell, 1, 1, (1,))], capacity)
    b = Dataset([Observation(0, cell, 1, 0, (0,)), Observation(0, cell, 1, 1, (0,))], capacity)
    return a, b