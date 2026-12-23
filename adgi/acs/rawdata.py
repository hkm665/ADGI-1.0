"""Instance-level data, and a guard against the entry point that has already thrown it away.

The 0.4 audit found that the compression signal never reads the data. That is a symptom. The
disease is upstream of the signal: if the dataset arrives as ``(cell, label, count)``, then the
identity of the things counted has already been discarded, and no downstream algorithm -- not a
better formula, not a larger sample -- can recover it. Two distinct objects that happen to share a
cell and a label are, at that point, literally the same record repeated.

So this module keeps three things that a count does not:

* ``instance_id`` -- which particular thing was observed;
* ``attrs`` -- the features of that thing, so identity is not confused with similarity;
* ``order`` -- when it was observed, because "the same instance twice" is a statement about time.

``require_identity`` is the guard. It does not raise for a missing *value*, it raises for a
dataset that was aggregated before it entered: a structure learner handed such a dataset can only
produce a number, never a finding.
"""
from __future__ import annotations

import dataclasses
from typing import Iterable


class AggregatedData(ValueError):
    """Raised when a dataset has no instance identity, so structure cannot be recovered."""


@dataclasses.dataclass(frozen=True)
class Observation:
    instance_id: int
    cell: tuple
    label: int
    step: int
    attrs: tuple = ()          # e.g. (parity,), kept so identity is not read as similarity


@dataclasses.dataclass
class Dataset:
    observations: list[Observation]
    instance_capacity: int = 20        # the id alphabet, needed to price a new instance

    # --- the three questions a count cannot answer -------------------------
    def instance_ids(self) -> list[int]:
        return [o.instance_id for o in self.observations]

    def distinct_instances(self) -> int:
        return len({o.instance_id for o in self.observations})

    def repeats(self) -> int:
        """Observations whose instance was already seen. Zero for an aggregated dataset."""
        seen, count = set(), 0
        for obs in self.observations:
            if obs.instance_id in seen:
                count += 1
            seen.add(obs.instance_id)
        return count

    def cell_label_counts(self) -> dict:
        out: dict = {}
        for obs in self.observations:
            out[(obs.cell, obs.label)] = out.get((obs.cell, obs.label), 0) + 1
        return out

    def by_instance(self) -> dict:
        out: dict = {}
        for obs in self.observations:
            out.setdefault(obs.instance_id, []).append(obs)
        return out

    def __len__(self) -> int:
        return len(self.observations)


def require_identity(dataset: Dataset) -> Dataset:
    """Refuse a dataset that cannot carry structure, instead of scoring it anyway."""
    if not isinstance(dataset, Dataset):
        raise AggregatedData(
            "expected a Dataset with instance identity; a list of (cell, label, count) rows "
            "cannot be scored for structure because the identities were dropped upstream")
    if any(o.instance_id is None for o in dataset.observations):
        raise AggregatedData("an observation without an instance_id cannot support structure")
    return dataset


def from_rows(rows: Iterable[dict], capacity: int = 20) -> Dataset:
    """Build from rows that carry an instance id; refuse rows that only carry counts."""
    observations = []
    for step, row in enumerate(rows):
        if "instance_id" not in row and "object" not in row:
            raise AggregatedData(
                "row has no instance identity (expected 'instance_id' or 'object'); "
                "aggregated counts cannot be used for structure learning")
        instance_id = row.get("instance_id", row.get("object"))
        cell = (row["frame"], row["subject"])
        observations.append(Observation(instance_id=int(instance_id), cell=cell,
                                        label=int(row["y"]), step=step,
                                        attrs=(int(instance_id) % 2,)))
    return Dataset(observations, instance_capacity=capacity)


def aggregate(dataset: Dataset) -> list[tuple]:
    """The lossy view, kept only so tests can show what it destroys."""
    return sorted(((cell, label, count)
                   for (cell, label), count in dataset.cell_label_counts().items()))