"""SQLite-backed residual allocation for indivisible corpus components.

This planner keeps component statistics and assignments on disk. It is an
experimental alternative to v5 hash assignment, not a change to the default.
"""
from __future__ import annotations

import itertools
import math
import sqlite3

SPLIT_NAMES = ("train", "validation", "test")
ALGORITHM = "smallest-seed-largest-first-multidimensional-residual-v3"


def assign_sqlite_components(
    db: sqlite3.Connection,
    *,
    train_fraction: float,
    validation_fraction: float,
    byte_balance_weight: float = 0.5,
) -> dict:
    """Assign precomputed component_stats rows without materializing all components."""
    weight = byte_balance_weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("byte_balance_weight must be a finite number in [0, 1]")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction + validation_fraction < 1):
        raise ValueError("split fractions must be positive and sum to less than one")
    fractions = {
        "train": float(train_fraction),
        "validation": float(validation_fraction),
        "test": 1.0 - float(train_fraction) - float(validation_fraction),
    }
    totals = db.execute(
        "SELECT COUNT(*), COALESCE(SUM(document_count), 0), COALESCE(SUM(byte_count), 0) FROM component_stats"
    ).fetchone()
    component_total, total_docs, total_bytes = totals
    if component_total < 3 or total_docs <= 0 or total_bytes <= 0:
        raise ValueError("residual-aware split requires at least three components with positive document and byte totals")
    targets_docs = {name: total_docs * fractions[name] for name in SPLIT_NAMES}
    targets_bytes = {name: total_bytes * fractions[name] for name in SPLIT_NAMES}

    def objective(doc_counts, byte_counts):
        doc_loss = sum(((doc_counts[n] - targets_docs[n]) / targets_docs[n]) ** 2 for n in SPLIT_NAMES)
        byte_loss = sum(((byte_counts[n] - targets_bytes[n]) / targets_bytes[n]) ** 2 for n in SPLIT_NAMES)
        return (1.0 - weight) * doc_loss + weight * byte_loss

    def priority(doc_count, byte_count):
        return (1.0 - weight) * (doc_count / total_docs) + weight * (byte_count / total_bytes)

    db.execute("ALTER TABLE component_stats ADD COLUMN split TEXT")
    seed = list(db.execute(
        "SELECT component_id, document_count, byte_count FROM component_stats "
        "ORDER BY ((1.0 - ?) * (document_count * 1.0 / ?) + ? * (byte_count * 1.0 / ?)) ASC, "
        "component_id COLLATE BINARY ASC LIMIT 3",
        (weight, total_docs, weight, total_bytes),
    ))
    best = None
    for permutation in itertools.permutations(seed):
        docs = {name: 0 for name in SPLIT_NAMES}
        sizes = {name: 0 for name in SPLIT_NAMES}
        assignments = []
        for name, (component_id, count, byte_count) in zip(SPLIT_NAMES, permutation):
            docs[name] += count
            sizes[name] += byte_count
            assignments.append((name, component_id))
        candidate = (objective(docs, sizes), tuple(assignments), docs, sizes)
        if best is None or candidate[0:2] < best[0:2]:
            best = candidate
    _, seed_assignments, doc_counts, byte_counts = best
    for name, component_id in seed_assignments:
        db.execute("UPDATE component_stats SET split = ? WHERE component_id = ?", (name, component_id))

    seed_ids = tuple(component_id for _, component_id in seed_assignments)
    cursor = db.execute(
        "SELECT component_id, document_count, byte_count FROM component_stats "
        "WHERE component_id NOT IN (?, ?, ?) "
        "ORDER BY ((1.0 - ?) * (document_count * 1.0 / ?) + ? * (byte_count * 1.0 / ?)) DESC, "
        "component_id COLLATE BINARY ASC",
        (*seed_ids, weight, total_docs, weight, total_bytes),
    )
    for component_id, count, byte_count in cursor:
        choices = []
        for name in SPLIT_NAMES:
            projected_docs = dict(doc_counts)
            projected_bytes = dict(byte_counts)
            projected_docs[name] += count
            projected_bytes[name] += byte_count
            loss = objective(projected_docs, projected_bytes)
            doc_deficit = (targets_docs[name] - doc_counts[name]) / targets_docs[name]
            byte_deficit = (targets_bytes[name] - byte_counts[name]) / targets_bytes[name]
            tie_deficit = (1.0 - weight) * doc_deficit + weight * byte_deficit
            choices.append((loss, -tie_deficit, name))
        _, _, selected = min(choices)
        db.execute("UPDATE component_stats SET split = ? WHERE component_id = ?", (selected, component_id))
        doc_counts[selected] += count
        byte_counts[selected] += byte_count

    db.execute(
        "CREATE TABLE document_splits (document_id TEXT PRIMARY KEY, split TEXT NOT NULL, "
        "component_sha256 TEXT NOT NULL, component_size INTEGER NOT NULL)"
    )
    component_count = 0
    largest_component = 0
    for component_id, count, byte_count, name in db.execute(
        "SELECT component_id, document_count, byte_count, split FROM component_stats "
        "ORDER BY component_id COLLATE BINARY"
    ):
        component_digest, actual_count = _component_digest(db, component_id)
        if actual_count != count:
            raise RuntimeError("component document count changed during residual allocation")
        db.execute(
            "INSERT INTO document_splits(document_id, split, component_sha256, component_size) "
            "SELECT document_id, ?, ?, ? FROM corpus_group_nodes WHERE parent_id = ? OR document_id = ?",
            (name, component_digest, count, component_id, component_id),
        )
        component_count += 1
        largest_component = max(largest_component, count)

    actual_docs = {name: doc_counts[name] for name in SPLIT_NAMES}
    actual_bytes = {name: byte_counts[name] for name in SPLIT_NAMES}
    if any(actual_docs[name] == 0 for name in SPLIT_NAMES):
        raise ValueError("residual-aware split did not populate all partitions")
    return {
        "algorithm": ALGORITHM,
        "byte_balance_weight": weight,
        "component_count": component_count,
        "largest_component_documents": largest_component,
        "component_document_counts": actual_docs,
        "document_targets": targets_docs,
        "document_actual": actual_docs,
        "document_residual": {n: actual_docs[n] - targets_docs[n] for n in SPLIT_NAMES},
        "document_max_abs_residual_fraction": max(abs(actual_docs[n] - targets_docs[n]) / targets_docs[n] for n in SPLIT_NAMES),
        "byte_targets": targets_bytes,
        "byte_actual": actual_bytes,
        "byte_residual": {n: actual_bytes[n] - targets_bytes[n] for n in SPLIT_NAMES},
        "byte_max_abs_residual_fraction": max(abs(actual_bytes[n] - targets_bytes[n]) / targets_bytes[n] for n in SPLIT_NAMES),
        "objective": objective(actual_docs, actual_bytes),
    }


def _component_digest(db: sqlite3.Connection, component_id: str) -> tuple[str, int]:
    import hashlib
    digest = hashlib.sha256()
    count = 0
    for (document_id,) in db.execute(
        "SELECT document_id FROM corpus_group_nodes WHERE parent_id = ? OR document_id = ? ORDER BY CAST(document_id AS BLOB)",
        (component_id, component_id),
    ):
        encoded = document_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        count += 1
    return digest.hexdigest(), count
