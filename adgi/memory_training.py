"""Leakage-resistant partitioning for explicitly approved CMR training exports.

This module does not approve data. It only partitions records that have already
passed the runtime's explicit training-approval gate.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Any, Iterable, Mapping


class MemoryTrainingSplitError(ValueError):
    """Invalid approved-memory corpus or split configuration."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def split_approved_memory_records(
    records: Iterable[Mapping[str, Any]],
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: str = "adgi-cmr-v1",
) -> dict[str, Any]:
    """Deterministically split approved records without separating linked groups.

    Records are joined into leakage groups when they share an entity identity
    (including versions), source hash, source reference, or causal component.
    Group assignment is stable for a given seed and never splits a group.
    """
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) or x < 0 for x in ratios):
        raise MemoryTrainingSplitError("split ratios must be finite non-negative numbers")
    if abs(sum(ratios) - 1.0) > 1e-9 or not any(x > 0 for x in ratios):
        raise MemoryTrainingSplitError("train/validation/test ratios must sum to 1")
    if not isinstance(seed, str) or not seed:
        raise MemoryTrainingSplitError("seed must be a non-empty string")

    items = [dict(record) for record in records]
    if not items:
        return {
            "train": [], "validation": [], "test": [],
            "manifest": {
                "seed": seed, "ratios": dict(zip(("train", "validation", "test"), ratios)),
                "group_count": 0, "record_count": 0, "corpus_fingerprint": hashlib.sha256(b"[]").hexdigest(),
                "groups_by_split": {},
                "records_by_split": {"train": 0, "validation": 0, "test": 0},
                "leakage_grouping": ["memory_id", "source_hash", "source_refs", "causal_group_id"],
            },
        }

    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    owners: dict[tuple[str, str], int] = {}
    seen_records: set[tuple[str, int]] = set()
    for index, item in enumerate(items):
        memory_id = item.get("memory_id")
        version = item.get("version")
        source_hash = item.get("source_hash")
        source_refs = item.get("source_refs")
        causal_group_id = item.get("causal_group_id")
        approval_ref = item.get("approval_ref")
        if not isinstance(memory_id, str) or not memory_id:
            raise MemoryTrainingSplitError(f"record {index} lacks memory_id")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise MemoryTrainingSplitError(f"record {index} has invalid version")
        if not isinstance(item.get("content"), str) or not item["content"]:
            raise MemoryTrainingSplitError(f"record {index} lacks content")
        if not isinstance(source_hash, str) or not source_hash:
            raise MemoryTrainingSplitError(f"record {index} lacks source_hash")
        if not isinstance(source_refs, (list, tuple)) or not source_refs or any(
            not isinstance(ref, str) or not ref for ref in source_refs
        ):
            raise MemoryTrainingSplitError(f"record {index} lacks valid source_refs")
        if not isinstance(causal_group_id, str) or not causal_group_id:
            raise MemoryTrainingSplitError(f"record {index} lacks causal_group_id")
        if not isinstance(approval_ref, str) or not approval_ref:
            raise MemoryTrainingSplitError(f"record {index} lacks explicit approval_ref")

        identity = (memory_id, version)
        if identity in seen_records:
            raise MemoryTrainingSplitError(f"duplicate memory version: {identity}")
        seen_records.add(identity)

        keys = [
            ("memory_id", memory_id),
            ("source_hash", source_hash),
            ("causal_group_id", causal_group_id),
        ]
        keys.extend(("source_ref", ref) for ref in source_refs)
        for key in keys:
            prior = owners.get(key)
            if prior is None:
                owners[key] = index
            else:
                union(index, prior)

    # Fingerprint the actual approved training snapshot, not only its lineage
    # identifiers. Content or approval changes must change the fingerprint even
    # when memory_id/version/source_hash happen to remain unchanged.
    corpus_manifest = sorted(
        _canonical({
            **item,
            "source_refs": sorted(item["source_refs"]),
        })
        for item in items
    )
    corpus_fingerprint = hashlib.sha256(
        _canonical(corpus_manifest).encode("utf-8")
    ).hexdigest()

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(items)):
        groups[find(index)].append(index)

    split_names = ("train", "validation", "test")
    cumulative = (train_ratio, train_ratio + validation_ratio, 1.0)
    output: dict[str, list[dict[str, Any]]] = {name: [] for name in split_names}
    group_counts = {name: 0 for name in split_names}
    assignments: list[dict[str, Any]] = []

    for members in sorted(groups.values(), key=lambda values: min(values)):
        member_ids = sorted(f'{items[i]["memory_id"]}@{items[i]["version"]}' for i in members)
        group_fingerprint = hashlib.sha256(_canonical(member_ids).encode("utf-8")).hexdigest()
        unit = int(hashlib.sha256(f"{seed}:{group_fingerprint}".encode("utf-8")).hexdigest()[:16], 16) / 2**64
        if unit < cumulative[0]:
            split = "train"
        elif unit < cumulative[1]:
            split = "validation"
        else:
            split = "test"
        group_counts[split] += 1
        output[split].extend(items[i] for i in members)
        assignments.append({"group_id": group_fingerprint, "split": split,
                            "record_count": len(members)})

    # Final invariant: no memory/source/causal group can occur in multiple splits.
    split_by_group = {item["group_id"]: item["split"] for item in assignments}
    if len(split_by_group) != len(assignments):
        raise MemoryTrainingSplitError("internal leakage-group identity collision")

    return {
        **output,
        "manifest": {
            "seed": seed,
            "ratios": dict(zip(split_names, ratios)),
            "group_count": len(groups),
            "record_count": len(items),
            "corpus_fingerprint": corpus_fingerprint,
            "groups_by_split": group_counts,
            "records_by_split": {name: len(output[name]) for name in split_names},
            "group_assignments": assignments,
            "leakage_grouping": ["memory_id", "source_hash", "source_refs", "causal_group_id"],
            "guarantee": "No shared memory version lineage, source hash, source reference, or causal component crosses splits.",
        },
    }
