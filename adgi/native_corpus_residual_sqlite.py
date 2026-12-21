"""SQLite-backed residual allocation for indivisible corpus components.

This planner keeps component statistics and assignments on disk. It is an
experimental alternative to v5 hash assignment, not a change to the default.
"""
from __future__ import annotations

import itertools
import math
import sqlite3

SPLIT_NAMES = ("train", "validation", "test")
ALGORITHM = "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement"


def _pairwise_swap_loss_delta(
    doc_counts, byte_counts, targets_docs, targets_bytes, weight,
    left_split, right_split, left_docs, left_bytes, right_docs, right_bytes,
):
    """Return the exact objective delta for swapping two indivisible components.

    This avoids allocating projected count dictionaries for every candidate
    pair in the bounded anchor search.
    """
    left_doc_before = doc_counts[left_split] / targets_docs[left_split] - 1.0
    right_doc_before = doc_counts[right_split] / targets_docs[right_split] - 1.0
    left_doc_after = (doc_counts[left_split] - left_docs + right_docs) / targets_docs[left_split] - 1.0
    right_doc_after = (doc_counts[right_split] - right_docs + left_docs) / targets_docs[right_split] - 1.0
    left_byte_before = byte_counts[left_split] / targets_bytes[left_split] - 1.0
    right_byte_before = byte_counts[right_split] / targets_bytes[right_split] - 1.0
    left_byte_after = (byte_counts[left_split] - left_bytes + right_bytes) / targets_bytes[left_split] - 1.0
    right_byte_after = (byte_counts[right_split] - right_bytes + left_bytes) / targets_bytes[right_split] - 1.0
    doc_delta = (left_doc_after ** 2 + right_doc_after ** 2
                 - left_doc_before ** 2 - right_doc_before ** 2)
    byte_delta = (left_byte_after ** 2 + right_byte_after ** 2
                  - left_byte_before ** 2 - right_byte_before ** 2)
    return (1.0 - weight) * doc_delta + weight * byte_delta


def _pairwise_swap_loss_delta_from_residuals(
    left_doc_residual, right_doc_residual,
    left_byte_residual, right_byte_residual,
    left_docs, left_bytes, right_docs, right_bytes,
    inv_left_doc_target, inv_right_doc_target,
    inv_left_byte_target, inv_right_byte_target,
    weight,
):
    """Compute an exact swap delta from cached normalized residuals.

    The caller maintains residuals as assignments change. This removes
    repeated objective evaluation and target divisions from the K-by-anchor
    hot loop while preserving the same weighted squared-residual objective.
    """
    left_doc_change = (right_docs - left_docs) * inv_left_doc_target
    right_doc_change = (left_docs - right_docs) * inv_right_doc_target
    left_byte_change = (right_bytes - left_bytes) * inv_left_byte_target
    right_byte_change = (left_bytes - right_bytes) * inv_right_byte_target

    doc_delta = (
        2.0 * left_doc_residual * left_doc_change
        + left_doc_change * left_doc_change
        + 2.0 * right_doc_residual * right_doc_change
        + right_doc_change * right_doc_change
    )
    byte_delta = (
        2.0 * left_byte_residual * left_byte_change
        + left_byte_change * left_byte_change
        + 2.0 * right_byte_residual * right_byte_change
        + right_byte_change * right_byte_change
    )
    return (1.0 - weight) * doc_delta + weight * byte_delta


def assign_sqlite_components(
    db: sqlite3.Connection,
    *,
    train_fraction: float,
    validation_fraction: float,
    byte_balance_weight: float = 0.5,
    digest_strategy: str = "batched",
) -> dict:
    """Assign precomputed component_stats rows without materializing all components."""
    weight = byte_balance_weight
    if digest_strategy not in ("legacy_per_component", "batched"):
        raise ValueError("digest_strategy must be 'legacy_per_component' or 'batched'")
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

    import time
    phase_seconds = {}
    phase_started = time.perf_counter()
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

    phase_seconds["seed_and_greedy_assignment"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()

    # Deterministic single-component local refinement repairs greedy LPT
    # overshoot without splitting connected components or materializing them.
    refinement_passes = 0
    refinement_moves = 0
    max_refinement_passes = 16
    for _ in range(max_refinement_passes):
        pass_moves = 0
        for component_id, count, byte_count, current_split in db.execute(
            "SELECT component_id, document_count, byte_count, split FROM component_stats "
            "ORDER BY component_id COLLATE BINARY"
        ):
            current_loss = objective(doc_counts, byte_counts)
            best_loss = current_loss
            best_split = current_split
            for candidate_split in SPLIT_NAMES:
                if candidate_split == current_split:
                    continue
                projected_docs = dict(doc_counts)
                projected_bytes = dict(byte_counts)
                projected_docs[current_split] -= count
                projected_bytes[current_split] -= byte_count
                projected_docs[candidate_split] += count
                projected_bytes[candidate_split] += byte_count
                candidate_loss = objective(projected_docs, projected_bytes)
                if candidate_loss < best_loss - 1e-18:
                    best_loss = candidate_loss
                    best_split = candidate_split
            if best_split != current_split:
                db.execute(
                    "UPDATE component_stats SET split = ? WHERE component_id = ?",
                    (best_split, component_id),
                )
                doc_counts[current_split] -= count
                byte_counts[current_split] -= byte_count
                doc_counts[best_split] += count
                byte_counts[best_split] += byte_count
                pass_moves += 1
        refinement_passes += 1
        refinement_moves += pass_moves
        if pass_moves == 0:
            break
    else:
        raise RuntimeError("residual local refinement did not converge within the pass limit")


    phase_seconds["single_component_refinement"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()

    # Bounded deterministic pairwise swaps escape one-component local minima.
    # Preserve exhaustive candidates for <=512 components. Above that size,
    # cap the stable anchor set at 128 to bound O(K * 128) comparison work.
    pairwise_refinement_passes = 0
    pairwise_refinement_moves = 0
    pairwise_candidate_evaluations = 0
    anchor_limit = min(component_total, 128 if component_total > 512 else 512)
    candidate_rows = list(db.execute(
        "SELECT component_id, document_count, byte_count, split FROM component_stats "
        "ORDER BY component_id COLLATE BINARY LIMIT ?",
        (anchor_limit,),
    ))
    candidate_splits = {row[0]: row[3] for row in candidate_rows}
    candidate_ids = set(candidate_splits)
    moved_splits = {}

    # Cache inverse targets and normalized residuals once. They are updated
    # incrementally after each accepted swap, so candidate evaluation does
    # not need to rebuild the global objective or divide by targets.
    inverse_docs = {name: 1.0 / targets_docs[name] for name in SPLIT_NAMES}
    inverse_bytes = {name: 1.0 / targets_bytes[name] for name in SPLIT_NAMES}
    residual_docs = {
        name: (doc_counts[name] - targets_docs[name]) * inverse_docs[name]
        for name in SPLIT_NAMES
    }
    residual_bytes = {
        name: (byte_counts[name] - targets_bytes[name]) * inverse_bytes[name]
        for name in SPLIT_NAMES
    }

    for _ in range(8):
        pass_moves = 0
        for component_id, count, byte_count, stored_split in db.execute(
            "SELECT component_id, document_count, byte_count, split FROM component_stats "
            "ORDER BY component_id COLLATE BINARY"
        ):
            current_split = moved_splits.get(component_id, stored_split)
            is_candidate = component_id in candidate_ids
            best_delta = -1e-18
            best_partner = None
            for partner_id, partner_count, partner_bytes, _ in candidate_rows:
                if partner_id == component_id:
                    continue
                if is_candidate and partner_id <= component_id:
                    continue
                partner_split = candidate_splits[partner_id]
                if partner_split == current_split:
                    continue
                pairwise_candidate_evaluations += 1
                candidate_delta = _pairwise_swap_loss_delta_from_residuals(
                    residual_docs[current_split], residual_docs[partner_split],
                    residual_bytes[current_split], residual_bytes[partner_split],
                    count, byte_count, partner_count, partner_bytes,
                    inverse_docs[current_split], inverse_docs[partner_split],
                    inverse_bytes[current_split], inverse_bytes[partner_split],
                    weight,
                )
                if candidate_delta < best_delta:
                    best_delta = candidate_delta
                    best_partner = (partner_id, partner_count, partner_bytes, partner_split)
            if best_partner is not None:
                partner_id, partner_count, partner_bytes, partner_split = best_partner
                db.execute(
                    "UPDATE component_stats SET split = ? WHERE component_id = ?",
                    (partner_split, component_id),
                )
                db.execute(
                    "UPDATE component_stats SET split = ? WHERE component_id = ?",
                    (current_split, partner_id),
                )
                doc_counts[current_split] += partner_count - count
                byte_counts[current_split] += partner_bytes - byte_count
                doc_counts[partner_split] += count - partner_count
                byte_counts[partner_split] += byte_count - partner_bytes
                residual_docs[current_split] += (partner_count - count) * inverse_docs[current_split]
                residual_docs[partner_split] += (count - partner_count) * inverse_docs[partner_split]
                residual_bytes[current_split] += (partner_bytes - byte_count) * inverse_bytes[current_split]
                residual_bytes[partner_split] += (byte_count - partner_bytes) * inverse_bytes[partner_split]
                moved_splits[component_id] = partner_split
                moved_splits[partner_id] = current_split
                if component_id in candidate_splits:
                    candidate_splits[component_id] = partner_split
                candidate_splits[partner_id] = current_split
                pass_moves += 1
        pairwise_refinement_passes += 1
        pairwise_refinement_moves += pass_moves
        if pass_moves == 0:
            break
    else:
        raise RuntimeError("residual pairwise refinement did not converge within the pass limit")

    phase_seconds["pairwise_refinement"] = time.perf_counter() - phase_started
    digest_started = time.perf_counter()
    digest_cpu_started = __import__("time").process_time()
    db.execute(
        "CREATE TABLE document_splits (document_id TEXT PRIMARY KEY, split TEXT NOT NULL, "
        "component_sha256 TEXT NOT NULL, component_size INTEGER NOT NULL)"
    )
    component_count = 0
    largest_component = 0
    if digest_strategy == "legacy_per_component":
        # Reference implementation retained only for controlled performance ablation.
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
    else:
        # Production path: one ordered scan materializes every component digest.
        digest_component_count = _create_component_digest_table(db)
        for component_id, count, byte_count, name, component_digest, actual_count in db.execute(
            "SELECT s.component_id, s.document_count, s.byte_count, s.split, "
            "d.component_sha256, d.document_count "
            "FROM component_stats AS s JOIN temp.component_digests AS d "
            "ON d.component_id = s.component_id "
            "ORDER BY s.component_id COLLATE BINARY"
        ):
            if actual_count != count:
                raise RuntimeError("component document count changed during residual allocation")
            db.execute(
                "INSERT INTO document_splits(document_id, split, component_sha256, component_size) "
                "SELECT document_id, ?, ?, ? FROM corpus_group_nodes WHERE parent_id = ?",
                (name, component_digest, count, component_id),
            )
            component_count += 1
            largest_component = max(largest_component, count)
        if component_count != digest_component_count:
            raise RuntimeError("component digest scan did not cover every allocated component")
    digest_phase_seconds = __import__("time").perf_counter() - digest_started
    digest_phase_cpu_seconds = __import__("time").process_time() - digest_cpu_started

    actual_docs = {name: doc_counts[name] for name in SPLIT_NAMES}
    actual_bytes = {name: byte_counts[name] for name in SPLIT_NAMES}
    if any(actual_docs[name] == 0 for name in SPLIT_NAMES):
        raise ValueError("residual-aware split did not populate all partitions")
    return {
        "algorithm": ALGORITHM,
        "byte_balance_weight": weight,
        "refinement_passes": refinement_passes,
        "refinement_moves": refinement_moves,
        "pairwise_refinement_passes": pairwise_refinement_passes,
        "pairwise_refinement_moves": pairwise_refinement_moves,
        "pairwise_candidate_evaluations": pairwise_candidate_evaluations,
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
        "digest_strategy": digest_strategy,
        "component_digest_phase_seconds": digest_phase_seconds,
        "component_digest_phase_cpu_seconds": digest_phase_cpu_seconds,
        "phase_seconds": {**phase_seconds, "component_digest_materialization": digest_phase_seconds},
    }


def _create_component_digest_table(db: sqlite3.Connection) -> int:
    """Materialize exact component digests from one ordered SQLite scan."""
    import hashlib

    db.execute(
        "CREATE TEMP TABLE component_digests ("
        "component_id TEXT PRIMARY KEY, component_sha256 TEXT NOT NULL, "
        "document_count INTEGER NOT NULL)"
    )
    cursor = db.execute(
        "SELECT parent_id, document_id FROM corpus_group_nodes "
        "ORDER BY parent_id COLLATE BINARY, CAST(document_id AS BLOB)"
    )
    current_component = None
    digest = None
    count = 0
    component_count = 0

    def flush():
        if current_component is not None:
            db.execute(
                "INSERT INTO temp.component_digests(component_id, component_sha256, document_count) "
                "VALUES (?, ?, ?)",
                (current_component, digest.hexdigest(), count),
            )

    for component_id, document_id in cursor:
        if component_id != current_component:
            flush()
            current_component = component_id
            digest = hashlib.sha256()
            count = 0
            component_count += 1
        encoded = document_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        count += 1
    flush()
    return component_count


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
