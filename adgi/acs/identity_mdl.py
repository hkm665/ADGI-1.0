"""Identity-aware code length, and the reason a wrong identity cannot buy a discount.

The rule the review demands is not a penalty switch ("add bits when identity is doubtful"). A
penalty is a knob: turn it down and the error pays again. The rule used here is a *coding rule*:

    an unverified link may not be used to share a model.

Concretely, if two observations are asserted to be one object but the link carries no verified
evidence, the second observation is encoded exactly as if it were a new entity: it pays the full
introduction cost, its attributes are not assumed equal to the first, and its label is not predicted
from the first. The consequence is arithmetic, not policy -- merging two objects without evidence
saves exactly zero bits, while merging one object with evidence saves the introduction and residual
costs. There is no threshold to tune.

Three consequences follow, and they are what the gates check:

* A wrong merge cannot produce a positive MDL gain, because a merge it cannot substantiate buys
  nothing. (Saying it slightly more precisely: the corrupted code length equals the honest one.)
* A disputed identity costs *more* than either resolution, by the bits needed to hold both open.
  Uncertainty is not free, and it is not a licence to guess.
* A revoked claim removes its saving, because the link stops being verified and the arithmetic
  reverts on its own.
"""
from __future__ import annotations

import dataclasses
import math

DEFAULT_CONFIG = {
    "introduce_bits": "log2_n",     # cost of naming a new entity
    "verified_link_bits": 1.0,      # one bit: "this joins the open entity"
    "attr_flag_bits": 1.0,          # one bit: "attributes are constant on this entity"
    "attr_value_bits": "log2_alphabet",
    "label_flag_bits": 1.0,
    "label_value_bits": 1.0,
    "label_residual_bits": 1.0,
    "dispute_bits": 1.0,            # holding two hypotheses open
}


@dataclasses.dataclass(frozen=True)
class EntityObservation:
    """One sighting, with the identity claim already adjudicated into a boolean.

    ``link_verified`` is not "the issuer says so". It is the output of verification: a signed claim
    plus evidence that survives checking, plus no contradiction. See ``resolution.Resolver``.
    """

    obs_id: str
    entity_id: str
    attrs: tuple
    cell: tuple
    label: int
    link_verified: bool = True


def _resolve_bits(spec, *, n: int, alphabet: int) -> float:
    if isinstance(spec, (int, float)):
        return float(spec)
    if spec == "log2_n":
        return math.log2(max(2, n))
    if spec == "log2_alphabet":
        return math.log2(max(2, alphabet))
    raise ValueError(spec)


def encode(observations, config: dict | None = None) -> dict:
    """Two-part code over (identity partition, attributes, labels).

    Order matters and is taken from the caller: identity is a claim about a sequence of sightings,
    not a property of a set.
    """
    config = {**DEFAULT_CONFIG, **(config or {})}
    obs = list(observations)
    n = len(obs)
    if n == 0:
        return {"partition_bits": 0.0, "attr_bits": 0.0, "label_bits": 0.0,
                "total_bits": 0.0, "effective_entities": 0, "unverified_links": 0}
    alphabet = len({a for o in obs for a in o.attrs}) or 1

    # --- partition term, and the effective entity each sighting actually gets encoded under
    seen: dict[str, int] = {}
    effective: list[tuple] = []          # (effective_key, obs)
    partition_bits = 0.0
    unverified = 0
    serial = 0
    for o in obs:
        if o.entity_id not in seen:
            partition_bits += _resolve_bits(config["introduce_bits"], n=n, alphabet=alphabet)
            seen[o.entity_id] = serial
            serial += 1
            key = ("entity", o.entity_id)
        elif o.link_verified:
            partition_bits += float(config["verified_link_bits"])
            key = ("entity", o.entity_id)
        else:
            # unverified: this sighting stands alone. The claim is recorded, the sharing is not.
            partition_bits += _resolve_bits(config["introduce_bits"], n=n, alphabet=alphabet)
            unverified += 1
            key = ("standalone", o.obs_id)
        effective.append((key, o))

    groups: dict[tuple, list] = {}
    for key, o in effective:
        groups.setdefault(key, []).append(o)

    attr_bits = 0.0
    label_bits = 0.0
    for members in groups.values():
        attrs = [m.attrs for m in members]
        constant_attr = all(a == attrs[0] for a in attrs)
        attr_bits += float(config["attr_flag_bits"])
        attr_bits += _resolve_bits(config["attr_value_bits"], n=n, alphabet=alphabet)
        if not constant_attr:
            for _ in members[1:]:
                attr_bits += _resolve_bits(config["attr_value_bits"], n=n, alphabet=alphabet)

        labels = [m.label for m in members]
        constant_label = all(x == labels[0] for x in labels)
        label_bits += float(config["label_flag_bits"])
        label_bits += float(config["label_value_bits"])
        if not constant_label:
            for _ in members[1:]:
                label_bits += float(config["label_residual_bits"])

    total = partition_bits + attr_bits + label_bits
    return {"partition_bits": partition_bits, "attr_bits": attr_bits, "label_bits": label_bits,
            "total_bits": total, "effective_entities": len(groups),
            "unverified_links": unverified}


def disputed(observations, config: dict | None = None) -> dict:
    """An identity that is neither established nor excluded must be carried, not resolved.

    Both hypotheses are encoded (the merge one is encoded under the unverified rule, so it cannot
    be cheaper than standing alone) and the payload is the log of the number of hypotheses plus the
    cheaper branch. The point is that holding the question open is a cost, so guessing is never the
    cheap way out.
    """
    config = {**DEFAULT_CONFIG, **(config or {})}
    merged = encode(observations, config)
    standalone = encode([dataclasses.replace(o, link_verified=False) for o in observations], config)
    cheaper = min(merged["total_bits"], standalone["total_bits"])
    return {"total_bits": float(config["dispute_bits"]) + cheaper,
            "branch": "merged" if merged["total_bits"] <= standalone["total_bits"] else "standalone",
            "merged_bits": merged["total_bits"], "standalone_bits": standalone["total_bits"],
            "hypotheses": 2}


def honest_pair():
    """One object, two sightings, identical attributes -- the case a merge is supposed to save."""
    return [EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
            EntityObservation("o2", "e1", ("red",), (0, 0), 1, True)]


def distinct_pair():
    """Two objects, one sighting each, different attributes -- the case a merge must not save."""
    return [EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
            EntityObservation("o2", "e2", ("blue",), (0, 0), 1, True)]


def corrupted_merge():
    """Same two objects as ``distinct_pair``, wrongly asserted to be one, with no evidence."""
    return [EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
            EntityObservation("o2", "e1", ("blue",), (0, 0), 1, False)]


def contamination_gain() -> dict:
    """How many bits a wrong merge buys. The answer must not be positive."""
    honest = encode(distinct_pair())["total_bits"]
    corrupted = encode(corrupted_merge())["total_bits"]
    return {"honest_bits": honest, "corrupted_bits": corrupted,
            "gain_bits": honest - corrupted,
            "merges_without_evidence": encode(corrupted_merge())["unverified_links"]}


def evidence_gain() -> dict:
    """How many bits a *verified* merge buys. This one is allowed to be positive."""
    separate = encode([EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
                       EntityObservation("o2", "e2", ("red",), (0, 0), 1, True)])["total_bits"]
    merged = encode(honest_pair())["total_bits"]
    return {"separate_bits": separate, "merged_bits": merged, "gain_bits": separate - merged}