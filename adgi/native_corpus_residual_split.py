"""Deterministic residual-aware allocation of indivisible corpus components.

Experimental planner only; it is not the v5 shard-preparation default.
It balances document counts while preserving every connected component intact.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import permutations
import math

SPLITS = ("train", "validation", "test")
ALGORITHM = "smallest-seed-largest-first-normalized-residual-v2"


def assign_components_residual_aware(
    components: Iterable[Mapping[str, object]],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict:
    """Assign components by projected normalized squared count residual.

    Components are sorted largest-first with a stable UTF-8 ID tie-break.
    The three smallest components seed the partitions, in descending target
    fraction order, to avoid reserving giant components for small splits.
    Every remaining component is assigned to minimize the projected sum of
    squared relative deviations from target document counts.

    This deterministic greedy planner balances document counts only.
    """
    if not (math.isfinite(train_fraction) and math.isfinite(validation_fraction)
            and 0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("split fractions must be finite, positive, and sum to less than one")
    test_fraction = 1.0 - train_fraction - validation_fraction
    fractions = {"train": train_fraction, "validation": validation_fraction, "test": test_fraction}
    total = 0
    normalized = []
    seen = set()
    for item in components:
        if not isinstance(item, Mapping):
            raise TypeError("each component must be a mapping")
        component_id = item.get("component_id")
        count = item.get("document_count")
        if not isinstance(component_id, str) or not component_id:
            raise ValueError("component_id must be non-empty text")
        if component_id in seen:
            raise ValueError(f"duplicate component_id: {component_id}")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("document_count must be a positive integer")
        seen.add(component_id)
        total += count
        normalized.append((component_id, count))
    if not normalized:
        raise ValueError("at least one component is required")
    if len(normalized) < 3:
        raise ValueError("at least three indivisible components are required to populate all splits")

    targets = {name: total * fraction for name, fraction in fractions.items()}
    actual = {name: 0 for name in SPLITS}
    assignments = {}
    ordered = sorted(normalized, key=lambda row: (-row[1], row[0].encode("utf-8")))
    seed_order = sorted(SPLITS, key=lambda name: (-fractions[name], name))
    seed_components = sorted(normalized, key=lambda row: (row[1], row[0].encode("utf-8")))[:3]

    def seed_loss(split_order: tuple[str, ...]) -> tuple[float, tuple[str, ...]]:
        seeded_counts = {name: 0 for name in SPLITS}
        for (_, count), split in zip(seed_components, split_order):
            seeded_counts[split] += count
        loss = sum(
            ((seeded_counts[name] - targets[name]) / targets[name]) ** 2
            for name in SPLITS
        )
        return loss, split_order

    # Evaluate all six seed permutations so a giant among the only three
    # available components is assigned to the partition with the largest need.
    seed_assignment = min(permutations(SPLITS), key=seed_loss)
    for (component_id, count), split in zip(seed_components, seed_assignment):
        assignments[component_id] = split
        actual[split] += count
    seeded_ids = {component_id for component_id, _ in seed_components}

    def projected_loss(candidate: str, count: int) -> tuple[float, float, str]:
        loss = 0.0
        for name in SPLITS:
            projected = actual[name] + (count if name == candidate else 0)
            relative_error = (projected - targets[name]) / targets[name]
            loss += relative_error * relative_error
        deficit = targets[candidate] - actual[candidate]
        return loss, -deficit, candidate

    for component_id, count in ordered:
        if component_id in seeded_ids:
            continue
        chosen = min(SPLITS, key=lambda candidate: projected_loss(candidate, count))
        assignments[component_id] = chosen
        actual[chosen] += count

    residuals = {name: targets[name] - actual[name] for name in SPLITS}
    return {
        "algorithm": ALGORITHM,
        "unit": "documents",
        "total_documents": total,
        "component_count": len(normalized),
        "largest_component_documents": ordered[0][1],
        "target_documents": targets,
        "actual_documents": actual,
        "residual_documents": residuals,
        "absolute_residual_documents": {name: abs(value) for name, value in residuals.items()},
        "max_absolute_residual_fraction": max(abs(residuals[name]) / total for name in SPLITS),
        "all_splits_populated": all(actual[name] > 0 for name in SPLITS),
        "component_assignments": assignments,
    }
