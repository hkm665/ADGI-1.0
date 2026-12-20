"""Deterministic residual-aware allocation of indivisible corpus components.

Experimental planner only; it is not the v5 shard-preparation default.
It balances document counts while preserving every connected component intact.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math

SPLITS = ("train", "validation", "test")
ALGORITHM = "largest-first-normalized-residual-v1"


def assign_components_residual_aware(
    components: Iterable[Mapping[str, object]],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict:
    """Assign components by projected normalized squared count residual.

    Each component has a unique non-empty component_id and positive integer
    document_count. Components are processed largest-first with a stable ID
    tie-break. Empty splits are seeded first when at least three components
    exist. The remaining component is placed where the projected sum of
    squared relative deviations from target document counts is smallest.

    This planner balances document counts only, not bytes or semantic strata.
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
    # Seed with the three smallest components, not the largest: reserving a
    # giant component for validation/test can create avoidable severe skew.
    seed_components = sorted(normalized, key=lambda row: (row[1], row[0].encode("utf-8")))[:3]
    for (component_id, count), split in zip(seed_components, seed_order):
        assignments[component_id] = split
        actual[split] += count
    seeded_ids = {component_id for component_id, _ in seed_components}
    for component_id, count in ordered:
        if component_id in seeded_ids:
            continue
            def projected_loss(candidate: str) -> tuple[float, float, str]:
                loss = 0.0
                for name in SPLITS:
                    projected = actual[name] + (count if name == candidate else 0)
                    relative_error = (projected - targets[name]) / targets[name]
                    loss += relative_error * relative_error
                deficit = targets[candidate] - actual[candidate]
                return loss, -deficit, candidate
            chosen = min(SPLITS, key=projected_loss)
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
