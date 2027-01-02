"""Deterministic residual-aware allocation of indivisible corpus components.

Experimental planner only; it is not the v5 shard-preparation default.
It can balance document counts and, when supplied, byte totals.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import permutations
import math

SPLITS = ("train", "validation", "test")
ALGORITHM = "smallest-seed-largest-first-multidimensional-residual-v3"


def assign_components_residual_aware(
    components: Iterable[Mapping[str, object]],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    byte_balance_weight: float = 0.0,
) -> dict:
    """Assign indivisible components by a weighted normalized-residual objective.

    Document residual weight is 1 - byte_balance_weight and byte residual
    weight is byte_balance_weight. Byte optimization is active only when
    every component provides a positive integer byte_count. The default
    weight preserves the earlier document-only behavior.

    This deterministic largest-first greedy heuristic is not globally optimal.
    """
    if not (math.isfinite(train_fraction) and math.isfinite(validation_fraction)
            and 0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("split fractions must be finite, positive, and sum to less than one")
    if (isinstance(byte_balance_weight, bool)
            or not isinstance(byte_balance_weight, (int, float))
            or not math.isfinite(byte_balance_weight)
            or not 0 <= byte_balance_weight <= 1):
        raise ValueError("byte_balance_weight must be finite and between zero and one")

    test_fraction = 1.0 - train_fraction - validation_fraction
    fractions = {"train": train_fraction, "validation": validation_fraction, "test": test_fraction}
    normalized = []
    seen = set()
    total_docs = 0
    total_bytes = 0
    byte_presence = set()
    for item in components:
        if not isinstance(item, Mapping):
            raise TypeError("each component must be a mapping")
        component_id = item.get("component_id")
        count = item.get("document_count")
        byte_count = item.get("byte_count")
        if not isinstance(component_id, str) or not component_id:
            raise ValueError("component_id must be non-empty text")
        if component_id in seen:
            raise ValueError(f"duplicate component_id: {component_id}")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("document_count must be a positive integer")
        if byte_count is not None:
            if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
                raise ValueError("byte_count must be a positive integer when supplied")
            byte_presence.add(True)
        else:
            byte_presence.add(False)
        seen.add(component_id)
        total_docs += count
        if byte_count is not None:
            total_bytes += byte_count
        normalized.append((component_id, count, byte_count))

    if not normalized:
        raise ValueError("at least one component is required")
    if len(normalized) < 3:
        raise ValueError("at least three indivisible components are required to populate all splits")
    if len(byte_presence) > 1:
        raise ValueError("byte_count must be supplied for every component or none")
    has_bytes = byte_presence == {True}
    if byte_balance_weight > 0 and not has_bytes:
        raise ValueError("positive byte_balance_weight requires byte_count on every component")

    target_docs = {name: total_docs * fraction for name, fraction in fractions.items()}
    actual_docs = {name: 0 for name in SPLITS}
    target_bytes = ({name: total_bytes * fraction for name, fraction in fractions.items()}
                    if has_bytes else None)
    actual_bytes = ({name: 0 for name in SPLITS} if has_bytes else None)
    def component_priority(row: tuple[str, int, int | None]) -> float:
        _, count, byte_count = row
        document_share = count / total_docs
        if not has_bytes:
            return document_share
        byte_share = byte_count / total_bytes
        return (1.0 - byte_balance_weight) * document_share + byte_balance_weight * byte_share

    assignments = {}
    ordered = sorted(normalized, key=lambda row: (-component_priority(row), row[0].encode("utf-8")))
    seed_components = sorted(normalized, key=lambda row: (component_priority(row), row[0].encode("utf-8")))[:3]

    def projected_loss(counts: dict, byte_counts: dict | None) -> float:
        doc_loss = sum(((counts[name] - target_docs[name]) / target_docs[name]) ** 2 for name in SPLITS)
        if not has_bytes:
            return doc_loss
        byte_loss = sum(((byte_counts[name] - target_bytes[name]) / target_bytes[name]) ** 2 for name in SPLITS)
        return (1.0 - byte_balance_weight) * doc_loss + byte_balance_weight * byte_loss

    def seed_loss(split_order: tuple[str, ...]) -> tuple[float, tuple[str, ...]]:
        seeded_docs = {name: 0 for name in SPLITS}
        seeded_bytes = ({name: 0 for name in SPLITS} if has_bytes else None)
        for (_, count, byte_count), split in zip(seed_components, split_order):
            seeded_docs[split] += count
            if has_bytes:
                seeded_bytes[split] += byte_count
        return projected_loss(seeded_docs, seeded_bytes), split_order

    seed_assignment = min(permutations(SPLITS), key=seed_loss)
    for (component_id, count, byte_count), split in zip(seed_components, seed_assignment):
        assignments[component_id] = split
        actual_docs[split] += count
        if has_bytes:
            actual_bytes[split] += byte_count
    seeded_ids = {component_id for component_id, _, _ in seed_components}

    for component_id, count, byte_count in ordered:
        if component_id in seeded_ids:
            continue
        candidates = []
        for candidate in SPLITS:
            projected_docs = dict(actual_docs)
            projected_docs[candidate] += count
            projected_bytes = dict(actual_bytes) if has_bytes else None
            if has_bytes:
                projected_bytes[candidate] += byte_count
            document_deficit = (target_docs[candidate] - actual_docs[candidate]) / target_docs[candidate]
            if has_bytes:
                byte_deficit = (target_bytes[candidate] - actual_bytes[candidate]) / target_bytes[candidate]
                tie_break_deficit = (
                    (1.0 - byte_balance_weight) * document_deficit
                    + byte_balance_weight * byte_deficit
                )
            else:
                tie_break_deficit = document_deficit
            candidates.append((
                projected_loss(projected_docs, projected_bytes),
                -tie_break_deficit,
                candidate,
            ))
        chosen = min(candidates)[2]
        assignments[component_id] = chosen
        actual_docs[chosen] += count
        if has_bytes:
            actual_bytes[chosen] += byte_count

    residual_docs = {name: target_docs[name] - actual_docs[name] for name in SPLITS}
    result = {
        "algorithm": ALGORITHM,
        "unit": "documents_and_bytes" if has_bytes else "documents",
        "byte_balance_weight": byte_balance_weight if has_bytes else 0.0,
        "total_documents": total_docs,
        "component_count": len(normalized),
        "largest_component_documents": ordered[0][1],
        "target_documents": target_docs,
        "actual_documents": actual_docs,
        "residual_documents": residual_docs,
        "absolute_residual_documents": {name: abs(value) for name, value in residual_docs.items()},
        "max_absolute_residual_fraction": max(abs(residual_docs[name]) / total_docs for name in SPLITS),
        "all_splits_populated": all(actual_docs[name] > 0 for name in SPLITS),
        "component_assignments": assignments,
    }
    if has_bytes:
        residual_bytes = {name: target_bytes[name] - actual_bytes[name] for name in SPLITS}
        result.update({
            "total_bytes": total_bytes,
            "target_bytes": target_bytes,
            "actual_bytes": actual_bytes,
            "residual_bytes": residual_bytes,
            "max_absolute_byte_residual_fraction": max(abs(residual_bytes[name]) / total_bytes for name in SPLITS),
        })
    return result
