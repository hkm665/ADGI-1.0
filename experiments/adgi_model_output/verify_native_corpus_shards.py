"""Independently verify that prepared shards are an exact split of a source JSONL corpus.

The verifier streams the original corpus and compares every original record byte-for-byte
against the corresponding immutable shard. It does not materialize the corpus in memory.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

from adgi.generation_lifecycle import pin_current_generation, pin_generation
from adgi.streaming_jsonl import iter_document_text_spools
from adgi.streaming_normalization import normalized_identity_spool


def _iter_source_records(path: Path, *, chunk_size: int, include_provenance: bool = False):
    """Verifier-owned source reader; deliberately independent of the shard preparer."""
    for record in iter_document_text_spools(
        path, chunk_size=chunk_size, include_raw=True, include_metadata=include_provenance
    ):
        if include_provenance:
            document_id, text_spool, scalar_count, raw_spool, provenance = record
        else:
            document_id, text_spool, scalar_count, raw_spool = record
            provenance = None
        try:
            normalized, digest_hex, byte_length = normalized_identity_spool(text_spool)
            try:
                if include_provenance:
                    yield document_id, normalized, digest_hex, byte_length, raw_spool, provenance
                else:
                    yield document_id, normalized, digest_hex, byte_length, raw_spool
            finally:
                normalized.close()
        finally:
            text_spool.close()
            raw_spool.close()


def _independent_split_for_digest(digest_hex: str, train_fraction: float, validation_fraction: float) -> str:
    """Verifier-owned implementation of the documented 10,000-bucket split rule."""
    bucket = int.from_bytes(bytes.fromhex(digest_hex)[:8], byteorder="big", signed=False) % 10_000
    train_cutoff = int(train_fraction * 10_000)
    validation_cutoff = int((train_fraction + validation_fraction) * 10_000)
    if bucket < train_cutoff:
        return "train"
    if bucket < validation_cutoff:
        return "validation"
    return "test"


def _load_manifest(generation: Path) -> dict:
    """Load and validate a pinned generation without importing training code."""
    generation = Path(generation)
    manifest_path = generation / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("prepared shard manifest.json is required")
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate object key in corpus shard manifest: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"non-finite constant in corpus shard manifest: {value}")

    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("corpus shard manifest is invalid strict JSON") from exc
    if not isinstance(manifest, dict):
        raise ValueError("corpus shard manifest must be an object")
    schema = manifest.get("schema")
    supported = {
        "adgi-native-corpus-shards-v1",
        "adgi-native-corpus-shards-v2",
        "adgi-native-corpus-shards-v3",
        "adgi-native-corpus-shards-v4",
        "adgi-native-corpus-shards-v5",
    }
    if schema not in supported:
        raise ValueError("unsupported corpus shard manifest")
    if schema in {"adgi-native-corpus-shards-v3", "adgi-native-corpus-shards-v4", "adgi-native-corpus-shards-v5"}:
        generation_id = manifest.get("generation_id")
        if (
            not isinstance(generation_id, str)
            or not generation_id
            or generation.name != generation_id
            or generation.parent.name != "generations"
        ):
            raise ValueError("v3 shard manifest does not match its immutable generation directory")
    if schema in {"adgi-native-corpus-shards-v4", "adgi-native-corpus-shards-v5"}:
        source_digest = manifest.get("source_corpus_sha256")
        source_bytes = manifest.get("source_corpus_bytes")
        if not isinstance(source_digest, str) or len(source_digest) != 64 or any(
            char not in "0123456789abcdef" for char in source_digest
        ):
            raise ValueError("v4 shard manifest source corpus SHA-256 is invalid")
        if isinstance(source_bytes, bool) or not isinstance(source_bytes, int) or source_bytes < 1:
            raise ValueError("v4 shard manifest source corpus byte length is invalid")
    shard_hashes = manifest.get("shard_sha256")
    if not isinstance(shard_hashes, dict):
        raise ValueError("corpus shard manifest shard_sha256 must be an object")
    for name in ("train", "validation", "test"):
        shard_path = generation / f"{name}.jsonl"
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing {name}.jsonl shard")
        expected = shard_hashes.get(name)
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)
        ):
            raise ValueError(f"{name} shard SHA-256 is missing or invalid in manifest")
        if _sha256_file(shard_path) != expected:
            raise ValueError(f"{name} shard SHA-256 does not match manifest")
    return manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def _verify_v5_source_to_shards(source: Path, generation: Path, manifest: dict) -> dict:
    """Independently reconstruct v5 connected components and replay shard bytes.

    This intentionally does not import the preparer's grouping module or split
    helpers. SQLite holds graph state and exact-content representatives; text
    and normalized content remain streamed/spooled on disk.
    """
    split = manifest.get("split")
    if not isinstance(split, dict):
        raise ValueError("v5 source-to-shard grouping metadata is invalid")
    algorithm = split.get("algorithm")
    if algorithm == "connected-components-v1":
        expected_method = "sha256(connected-component document IDs) modulo 10000"
    elif algorithm == "smallest-seed-largest-first-multidimensional-residual-v3":
        expected_method = "smallest-seed largest-first multidimensional residual allocation over indivisible connected components"
    elif algorithm == "smallest-seed-largest-first-multidimensional-residual-v4-local-refinement":
        expected_method = "smallest-seed largest-first multidimensional residual allocation with deterministic local refinement over indivisible connected components"
    elif algorithm == "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement":
        expected_method = "smallest-seed largest-first multidimensional residual allocation with deterministic local and bounded pairwise-swap refinement over indivisible connected components"
    else:
        raise ValueError("v5 source-to-shard grouping algorithm is unsupported")
    if split.get("method") != expected_method:
        raise ValueError("v5 source-to-shard split method is unsupported")
    fields = ("source_document_id", "document_family_id", "canonical_url")
    if split.get("identity_fields") != list(fields):
        raise ValueError("v5 provenance identity field policy is unsupported")
    if split.get("identity_value_policy") != "trim outer whitespace; exact case-sensitive comparison; no URL canonicalization":
        raise ValueError("v5 provenance identity normalization policy is unsupported")
    if split.get("content_group_policy") != "NFC + whitespace-normalized UTF-8 bytes; digest and length index candidates; exact bytes compared before union":
        raise ValueError("v5 exact-content grouping policy is unsupported")
    if split.get("component_digest_encoding") != "sorted UTF-8 document IDs; each prefixed by 8-byte unsigned big-endian byte length":
        raise ValueError("v5 component digest encoding is unsupported")
    train_fraction = split.get("train_fraction")
    validation_fraction = split.get("validation_fraction")
    for value in (train_fraction, validation_fraction):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("v5 split fractions are invalid")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction + validation_fraction < 1):
        raise ValueError("v5 split fractions are invalid")

    source_stat_before = source.stat()
    source_digest = _sha256_file(source)
    if source_digest != manifest.get("source_corpus_sha256"):
        raise ValueError("source corpus SHA-256 does not match the shard manifest")
    if source_stat_before.st_size != manifest.get("source_corpus_bytes"):
        raise ValueError("source corpus byte length does not match the shard manifest")

    fd, db_name = tempfile.mkstemp(prefix="adgi-v5-replay-", suffix=".sqlite")
    os.close(fd)
    identity_spool = tempfile.TemporaryFile(mode="w+b")
    try:
        with sqlite3.connect(db_name) as db:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("CREATE TABLE nodes (document_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, component_size INTEGER NOT NULL, document_bytes INTEGER NOT NULL)")
            # Component membership is queried once per component during replay.
            # Without this covering index, that loop degenerates into a full nodes
            # table scan for every component (quadratic on mostly-singleton corpora).
            db.execute("CREATE INDEX nodes_parent_document ON nodes(parent_id, document_id COLLATE BINARY)")
            db.execute("CREATE TABLE identity_keys (namespace TEXT NOT NULL, identity_value TEXT NOT NULL, first_document_id TEXT NOT NULL, PRIMARY KEY(namespace, identity_value))")
            db.execute("CREATE TABLE content_keys (digest TEXT NOT NULL, byte_length INTEGER NOT NULL, byte_offset INTEGER NOT NULL, representative_id TEXT NOT NULL, PRIMARY KEY(digest, byte_length, byte_offset))")
            db.execute("CREATE INDEX content_lookup ON content_keys(digest, byte_length)")
            db.execute("CREATE TABLE assignments (document_id TEXT PRIMARY KEY, split TEXT NOT NULL, component_sha256 TEXT NOT NULL, component_size INTEGER NOT NULL)")

            def find(document_id):
                row = db.execute("SELECT parent_id FROM nodes WHERE document_id = ?", (document_id,)).fetchone()
                if row is None:
                    raise ValueError("v5 replay encountered an unknown component member")
                path = [document_id]
                parent = row[0]
                while parent != path[-1]:
                    path.append(parent)
                    row = db.execute("SELECT parent_id FROM nodes WHERE document_id = ?", (parent,)).fetchone()
                    if row is None:
                        raise ValueError("v5 replay disjoint-set parent is missing")
                    parent = row[0]
                root_id = parent
                if len(path) > 1:
                    db.executemany("UPDATE nodes SET parent_id = ? WHERE document_id = ?", ((root_id, item) for item in path[:-1]))
                return root_id

            def union(left, right):
                left_root, right_root = find(left), find(right)
                if left_root == right_root:
                    return
                left_size = db.execute("SELECT component_size FROM nodes WHERE document_id = ?", (left_root,)).fetchone()[0]
                right_size = db.execute("SELECT component_size FROM nodes WHERE document_id = ?", (right_root,)).fetchone()[0]
                if left_size < right_size or (left_size == right_size and left_root.encode("utf-8") > right_root.encode("utf-8")):
                    left_root, right_root = right_root, left_root
                    left_size, right_size = right_size, left_size
                db.execute("UPDATE nodes SET parent_id = ? WHERE document_id = ?", (left_root, right_root))
                db.execute("UPDATE nodes SET component_size = ? WHERE document_id = ?", (left_size + right_size, left_root))

            def connect_identity(namespace, value, document_id):
                if not isinstance(value, str) or not value.strip() or len(value) > 4096:
                    raise ValueError(f"v5 source provenance identity {namespace} is invalid")
                normalized_value = value.strip()
                row = db.execute("SELECT first_document_id FROM identity_keys WHERE namespace = ? AND identity_value = ?", (namespace, normalized_value)).fetchone()
                if row is None:
                    db.execute("INSERT INTO identity_keys(namespace, identity_value, first_document_id) VALUES (?, ?, ?)", (namespace, normalized_value, document_id))
                else:
                    union(document_id, row[0])

            def records():
                for record in iter_document_text_spools(source, chunk_size=65536, include_raw=True, include_metadata=True):
                    document_id, text_spool, _, raw_spool, provenance = record
                    try:
                        normalized, digest_hex, byte_length = normalized_identity_spool(text_spool)
                        try:
                            yield document_id, normalized, digest_hex, byte_length, raw_spool, provenance
                        finally:
                            normalized.close()
                    finally:
                        text_spool.close()
                        raw_spool.close()

            # Pass A: independently rebuild identity graph and exact-content edges.
            source_rows = 0
            for document_id, normalized, digest_hex, byte_length, raw_spool, provenance in records():
                try:
                    raw_spool.seek(0, os.SEEK_END)
                    raw_byte_count = raw_spool.tell()
                    raw_spool.seek(0)
                    db.execute("INSERT INTO nodes(document_id, parent_id, component_size, document_bytes) VALUES (?, ?, 1, ?)", (document_id, document_id, raw_byte_count))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate document_id in source corpus: {document_id}") from exc
                for field in fields:
                    value = (provenance or {}).get(field)
                    if value is not None:
                        connect_identity(field, value, document_id)
                # Stream the collision bucket from SQLite rather than fetching
                # all candidates into RAM; exact bytes still decide whether to union.
                candidates = db.execute(
                    "SELECT byte_offset, representative_id FROM content_keys "
                    "WHERE digest = ? AND byte_length = ? ORDER BY byte_offset",
                    (digest_hex, byte_length),
                )
                matched = False
                for offset, representative_id in candidates:
                    normalized.seek(0)
                    identity_spool.seek(offset)
                    remaining = byte_length
                    equal = True
                    while remaining:
                        size = min(65536, remaining)
                        left = normalized.read(size)
                        right = identity_spool.read(size)
                        if len(left) != size or len(right) != size or left != right:
                            equal = False
                            break
                        remaining -= size
                    if equal:
                        union(document_id, representative_id)
                        matched = True
                        break
                if not matched:
                    identity_spool.seek(0, os.SEEK_END)
                    offset = identity_spool.tell()
                    normalized.seek(0)
                    remaining = byte_length
                    while remaining:
                        block = normalized.read(min(65536, remaining))
                        if not block:
                            raise RuntimeError("normalized source spool ended unexpectedly during v5 replay")
                        identity_spool.write(block)
                        remaining -= len(block)
                    db.execute("INSERT INTO content_keys(digest, byte_length, byte_offset, representative_id) VALUES (?, ?, ?, ?)", (digest_hex, byte_length, offset, document_id))
                source_rows += 1

            # Flatten all trees once, then independently assign complete components.
            cursor = db.execute("SELECT document_id FROM nodes")
            while True:
                node_row = cursor.fetchone()
                if node_row is None:
                    break
                find(node_row[0])
            roots = db.execute("SELECT DISTINCT parent_id FROM nodes ORDER BY parent_id COLLATE BINARY")
            component_count = 0
            largest_component = 0
            component_counts = {"train": 0, "validation": 0, "test": 0}
            residual_replay = None

            if algorithm == "connected-components-v1":
                for (root_id,) in roots:
                    members = db.execute("SELECT document_id FROM nodes WHERE parent_id = ? ORDER BY document_id COLLATE BINARY", (root_id,))
                    digest = hashlib.sha256()
                    member_count = 0
                    for (member_id,) in members:
                        encoded = member_id.encode("utf-8")
                        digest.update(len(encoded).to_bytes(8, "big"))
                        digest.update(encoded)
                        member_count += 1
                    if member_count == 0:
                        raise ValueError("v5 replay found an empty connected component")
                    component_sha = digest.hexdigest()
                    bucket = int.from_bytes(bytes.fromhex(component_sha)[:8], "big") % 10000
                    if bucket < int(train_fraction * 10000):
                        name = "train"
                    elif bucket < int((train_fraction + validation_fraction) * 10000):
                        name = "validation"
                    else:
                        name = "test"
                    members_for_assignment = db.execute(
                        "SELECT document_id FROM nodes WHERE parent_id = ? ORDER BY document_id COLLATE BINARY",
                        (root_id,),
                    )
                    db.executemany(
                        "INSERT INTO assignments(document_id, split, component_sha256, component_size) VALUES (?, ?, ?, ?)",
                        ((member_id, name, component_sha, member_count) for (member_id,) in members_for_assignment),
                    )
                    component_count += 1
                    largest_component = max(largest_component, member_count)
                    component_counts[name] += member_count
            else:
                weight = split.get("residual_allocation", {}).get("byte_balance_weight")
                if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
                    raise ValueError("v5 residual byte balance weight is invalid")
                db.execute(
                    "CREATE TABLE replay_component_stats (component_id TEXT PRIMARY KEY, document_count INTEGER NOT NULL, byte_count INTEGER NOT NULL, split TEXT)"
                )
                db.execute(
                    "INSERT INTO replay_component_stats(component_id, document_count, byte_count) "
                    "SELECT parent_id, COUNT(*), SUM(document_bytes) FROM nodes GROUP BY parent_id"
                )
                totals = db.execute(
                    "SELECT COUNT(*), SUM(document_count), SUM(byte_count) FROM replay_component_stats"
                ).fetchone()
                component_count, total_docs, total_bytes = totals
                if component_count < 3 or total_docs <= 0 or total_bytes <= 0:
                    raise ValueError("v5 residual replay requires at least three non-empty components")
                fractions = {
                    "train": train_fraction,
                    "validation": validation_fraction,
                    "test": 1.0 - train_fraction - validation_fraction,
                }
                targets_docs = {name: total_docs * fractions[name] for name in fractions}
                targets_bytes = {name: total_bytes * fractions[name] for name in fractions}

                def residual_objective(doc_counts, byte_counts):
                    doc_loss = sum(((doc_counts[n] - targets_docs[n]) / targets_docs[n]) ** 2 for n in fractions)
                    byte_loss = sum(((byte_counts[n] - targets_bytes[n]) / targets_bytes[n]) ** 2 for n in fractions)
                    return (1.0 - weight) * doc_loss + weight * byte_loss

                seed = list(db.execute(
                    "SELECT component_id, document_count, byte_count FROM replay_component_stats "
                    "ORDER BY ((1.0 - ?) * (document_count * 1.0 / ?) + ? * (byte_count * 1.0 / ?)) ASC, "
                    "component_id COLLATE BINARY ASC LIMIT 3",
                    (weight, total_docs, weight, total_bytes),
                ))
                best = None
                split_names = ("train", "validation", "test")
                for permutation in itertools.permutations(seed):
                    doc_counts = {name: 0 for name in split_names}
                    byte_counts = {name: 0 for name in split_names}
                    seed_assignments = []
                    for name, (component_id, count, byte_count) in zip(split_names, permutation):
                        doc_counts[name] += count
                        byte_counts[name] += byte_count
                        seed_assignments.append((name, component_id))
                    candidate = (residual_objective(doc_counts, byte_counts), tuple(seed_assignments), doc_counts, byte_counts)
                    if best is None or candidate[0:2] < best[0:2]:
                        best = candidate
                _, seed_assignments, doc_counts, byte_counts = best
                for name, component_id in seed_assignments:
                    db.execute("UPDATE replay_component_stats SET split = ? WHERE component_id = ?", (name, component_id))
                seed_ids = tuple(component_id for _, component_id in seed_assignments)
                remaining = db.execute(
                    "SELECT component_id, document_count, byte_count FROM replay_component_stats "
                    "WHERE component_id NOT IN (?, ?, ?) "
                    "ORDER BY ((1.0 - ?) * (document_count * 1.0 / ?) + ? * (byte_count * 1.0 / ?)) DESC, "
                    "component_id COLLATE BINARY ASC",
                    (*seed_ids, weight, total_docs, weight, total_bytes),
                )
                for component_id, count, byte_count in remaining:
                    choices = []
                    for name in split_names:
                        projected_docs = dict(doc_counts)
                        projected_bytes = dict(byte_counts)
                        projected_docs[name] += count
                        projected_bytes[name] += byte_count
                        loss = residual_objective(projected_docs, projected_bytes)
                        doc_deficit = (targets_docs[name] - doc_counts[name]) / targets_docs[name]
                        byte_deficit = (targets_bytes[name] - byte_counts[name]) / targets_bytes[name]
                        tie_deficit = (1.0 - weight) * doc_deficit + weight * byte_deficit
                        choices.append((loss, -tie_deficit, name))
                    _, _, selected = min(choices)
                    db.execute("UPDATE replay_component_stats SET split = ? WHERE component_id = ?", (selected, component_id))
                    doc_counts[selected] += count
                    byte_counts[selected] += byte_count

                refinement_passes = 0
                refinement_moves = 0
                if algorithm in ("smallest-seed-largest-first-multidimensional-residual-v4-local-refinement", "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement"):
                    for _ in range(16):
                        pass_moves = 0
                        for component_id, count, byte_count, current_split in db.execute(
                            "SELECT component_id, document_count, byte_count, split FROM replay_component_stats "
                            "ORDER BY component_id COLLATE BINARY"
                        ):
                            current_loss = residual_objective(doc_counts, byte_counts)
                            best_loss = current_loss
                            best_split = current_split
                            for candidate_split in split_names:
                                if candidate_split == current_split:
                                    continue
                                projected_docs = dict(doc_counts)
                                projected_bytes = dict(byte_counts)
                                projected_docs[current_split] -= count
                                projected_bytes[current_split] -= byte_count
                                projected_docs[candidate_split] += count
                                projected_bytes[candidate_split] += byte_count
                                candidate_loss = residual_objective(projected_docs, projected_bytes)
                                if candidate_loss < best_loss - 1e-18:
                                    best_loss = candidate_loss
                                    best_split = candidate_split
                            if best_split != current_split:
                                db.execute(
                                    "UPDATE replay_component_stats SET split = ? WHERE component_id = ?",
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
                        raise ValueError("v5 residual local refinement did not converge within the pass limit")

                pairwise_refinement_passes = 0
                pairwise_refinement_moves = 0
                if algorithm == "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement":
                    
                    # Bounded deterministic pairwise swaps escape one-component local minima.
                    # Preserve exhaustive candidates for <=512 components. Above that size,
                    # cap the stable anchor set at 128 to bound O(K * 128) comparison work.
                    anchor_limit = min(component_count, 128 if component_count > 512 else 512)
                    candidate_rows = list(db.execute(
                        "SELECT component_id, document_count, byte_count, split FROM replay_component_stats "
                        "ORDER BY component_id COLLATE BINARY LIMIT ?",
                        (anchor_limit,),
                    ))
                    candidate_splits = {row[0]: row[3] for row in candidate_rows}
                    candidate_ids = set(candidate_splits)
                    moved_splits = {}
                    for _ in range(8):
                        pair_pass_moves = 0
                        for component_id, count, byte_count, stored_split in db.execute(
                            "SELECT component_id, document_count, byte_count, split FROM replay_component_stats "
                            "ORDER BY component_id COLLATE BINARY"
                        ):
                            current_split = moved_splits.get(component_id, stored_split)
                            is_candidate = component_id in candidate_ids
                            best_loss = residual_objective(doc_counts, byte_counts)
                            best_partner = None
                            for partner_id, partner_count, partner_bytes, _ in candidate_rows:
                                if partner_id == component_id:
                                    continue
                                if is_candidate and partner_id <= component_id:
                                    continue
                                partner_split = candidate_splits[partner_id]
                                if partner_split == current_split:
                                    continue
                                projected_docs = dict(doc_counts)
                                projected_bytes = dict(byte_counts)
                                projected_docs[current_split] += partner_count - count
                                projected_bytes[current_split] += partner_bytes - byte_count
                                projected_docs[partner_split] += count - partner_count
                                projected_bytes[partner_split] += byte_count - partner_bytes
                                candidate_loss = residual_objective(projected_docs, projected_bytes)
                                if candidate_loss < best_loss - 1e-18:
                                    best_loss = candidate_loss
                                    best_partner = (partner_id, partner_count, partner_bytes, partner_split)
                            if best_partner is not None:
                                partner_id, partner_count, partner_bytes, partner_split = best_partner
                                db.execute(
                                    "UPDATE replay_component_stats SET split = ? WHERE component_id = ?",
                                    (partner_split, component_id),
                                )
                                db.execute(
                                    "UPDATE replay_component_stats SET split = ? WHERE component_id = ?",
                                    (current_split, partner_id),
                                )
                                doc_counts[current_split] += partner_count - count
                                byte_counts[current_split] += partner_bytes - byte_count
                                doc_counts[partner_split] += count - partner_count
                                byte_counts[partner_split] += byte_count - partner_bytes
                                moved_splits[component_id] = partner_split
                                moved_splits[partner_id] = current_split
                                if component_id in candidate_splits:
                                    candidate_splits[component_id] = partner_split
                                candidate_splits[partner_id] = current_split
                                pair_pass_moves += 1
                        pairwise_refinement_passes += 1
                        pairwise_refinement_moves += pair_pass_moves
                        if pair_pass_moves == 0:
                            break
                    else:
                        raise ValueError("residual pairwise refinement did not converge within the pass limit")
                

                for component_id, count, byte_count, name in db.execute(
                    "SELECT component_id, document_count, byte_count, split FROM replay_component_stats ORDER BY component_id COLLATE BINARY"
                ):
                    digest = hashlib.sha256()
                    members = db.execute(
                        "SELECT document_id FROM nodes WHERE parent_id = ? ORDER BY document_id COLLATE BINARY",
                        (component_id,),
                    )
                    member_count = 0
                    for (member_id,) in members:
                        encoded = member_id.encode("utf-8")
                        digest.update(len(encoded).to_bytes(8, "big"))
                        digest.update(encoded)
                        member_count += 1
                    if member_count != count:
                        raise ValueError("v5 residual component size differs from independently reconstructed graph")
                    component_sha = digest.hexdigest()
                    db.execute(
                        "INSERT INTO assignments(document_id, split, component_sha256, component_size) "
                        "SELECT document_id, ?, ?, ? FROM nodes WHERE parent_id = ?",
                        (name, component_sha, count, component_id),
                    )
                    component_counts[name] += count
                    largest_component = max(largest_component, count)

                residual_replay = {
                    "algorithm": algorithm,
                    "byte_balance_weight": weight,
                    **({"refinement_passes": refinement_passes, "refinement_moves": refinement_moves} if algorithm in ("smallest-seed-largest-first-multidimensional-residual-v4-local-refinement", "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement") else {}),
                    **({"pairwise_refinement_passes": pairwise_refinement_passes, "pairwise_refinement_moves": pairwise_refinement_moves} if algorithm == "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement" else {}),
                    "component_count": component_count,
                    "largest_component_documents": largest_component,
                    "component_document_counts": dict(component_counts),
                    "document_targets": targets_docs,
                    "document_actual": dict(doc_counts),
                    "document_residual": {n: doc_counts[n] - targets_docs[n] for n in split_names},
                    "document_max_abs_residual_fraction": max(abs(doc_counts[n] - targets_docs[n]) / targets_docs[n] for n in split_names),
                    "byte_targets": targets_bytes,
                    "byte_actual": dict(byte_counts),
                    "byte_residual": {n: byte_counts[n] - targets_bytes[n] for n in split_names},
                    "byte_max_abs_residual_fraction": max(abs(byte_counts[n] - targets_bytes[n]) / targets_bytes[n] for n in split_names),
                    "objective": residual_objective(doc_counts, byte_counts),
                }
                reported_residual = split.get("residual_allocation")
                if not isinstance(reported_residual, dict):
                    raise ValueError("v5 residual allocation report is missing or invalid")
                # Runtime diagnostics describe the writer process, not the
                # deterministic allocation. Validate their shape separately,
                # then compare only replayable semantic fields.
                semantic_report = dict(reported_residual)
                for diagnostic_key in (
                    "digest_strategy",
                    "component_digest_phase_seconds",
                    "component_digest_phase_cpu_seconds",
                    "phase_seconds",
                    "pairwise_candidate_evaluations",
                ):
                    semantic_report.pop(diagnostic_key, None)
                if "pairwise_candidate_evaluations" in reported_residual:
                    evaluations = reported_residual["pairwise_candidate_evaluations"]
                    if isinstance(evaluations, bool) or not isinstance(evaluations, int) or evaluations < 0:
                        raise ValueError("v5 residual pairwise evaluation diagnostic is invalid")
                for timing_key in (
                    "component_digest_phase_seconds",
                    "component_digest_phase_cpu_seconds",
                ):
                    if timing_key in reported_residual:
                        timing = reported_residual[timing_key]
                        if isinstance(timing, bool) or not isinstance(timing, (int, float)) or not math.isfinite(timing) or timing < 0:
                            raise ValueError("v5 residual digest timing diagnostic is invalid")
                if "phase_seconds" in reported_residual:
                    phase_seconds = reported_residual["phase_seconds"]
                    allowed_phases = {
                        "seed_and_greedy_assignment",
                        "single_component_refinement",
                        "pairwise_refinement",
                        "component_digest_materialization",
                    }
                    if not isinstance(phase_seconds, dict) or not set(phase_seconds).issubset(allowed_phases):
                        raise ValueError("v5 residual allocator phase timing diagnostic is invalid")
                    for timing in phase_seconds.values():
                        if isinstance(timing, bool) or not isinstance(timing, (int, float)) or not math.isfinite(timing) or timing < 0:
                            raise ValueError("v5 residual allocator phase timing diagnostic is invalid")
                if "digest_strategy" in reported_residual and reported_residual["digest_strategy"] not in ("legacy_per_component", "batched"):
                    raise ValueError("v5 residual digest strategy diagnostic is invalid")
                if residual_replay != semantic_report:
                    raise ValueError("v5 residual allocation report differs from independently replayed component assignments")

            if component_count != split.get("component_count") or largest_component != split.get("largest_component_documents"):
                raise ValueError("v5 component count/maximum size does not match source-derived graph")
            if component_counts != split.get("component_document_counts"):
                raise ValueError("v5 component partition counts do not match source-derived graph")
            if any(value == 0 for value in component_counts.values()):
                raise ValueError("v5 source-derived grouping leaves a partition empty")

            provenance_meta = manifest.get("source_provenance")
            if not isinstance(provenance_meta, dict) or provenance_meta.get("file") != "source_provenance.jsonl":
                raise ValueError("v5 source provenance manifest binding is invalid")
            provenance_path = generation / "source_provenance.jsonl"
            if not provenance_path.is_file():
                raise ValueError("v5 source provenance sidecar is missing")
            provenance_handle = provenance_path.open("rb")
            provenance_digest = hashlib.sha256()
            provenance_rows = 0
            shard_names = ("train", "validation", "test")
            handles = {name: (generation / f"{name}.jsonl").open("rb") for name in shard_names}
            shard_digesters = {name: hashlib.sha256() for name in shard_names}
            shard_counts = {name: 0 for name in shard_names}
            try:
                # Pass B: source-derived component labels drive byte-exact shard replay.
                for document_id, normalized, digest_hex, byte_length, raw_spool, provenance in records():
                    assignment = db.execute("SELECT split FROM assignments WHERE document_id = ?", (document_id,)).fetchone()
                    if assignment is None:
                        raise ValueError("v5 source document has no reconstructed split assignment")
                    name = assignment[0]
                    raw_spool.seek(0)
                    while True:
                        block = raw_spool.read(65536)
                        if not block:
                            break
                        actual = handles[name].read(len(block))
                        if actual != block:
                            raise ValueError(f"{name} shard content or group-aware split membership differs from source")
                        shard_digesters[name].update(actual)
                    expected_row = (json.dumps({"document_id": document_id, **(provenance or {})}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    actual_row = provenance_handle.readline()
                    if actual_row != expected_row:
                        raise ValueError("source provenance sidecar differs from source corpus metadata")
                    provenance_digest.update(actual_row)
                    provenance_rows += 1
                    shard_counts[name] += 1
                if provenance_handle.read(1):
                    raise ValueError("source provenance sidecar contains extra rows")
                for name, handle in handles.items():
                    if handle.read(1):
                        raise ValueError(f"{name} shard contains records not present in the source corpus")
            finally:
                provenance_handle.close()
                for handle in handles.values():
                    handle.close()

            if provenance_digest.hexdigest() != provenance_meta.get("sha256") or provenance_rows != provenance_meta.get("document_rows"):
                raise ValueError("source-derived provenance digest/row count does not match v5 manifest")
            expected_hashes = manifest.get("shard_sha256")
            expected_counts = manifest.get("document_counts")
            for name in shard_names:
                if shard_digesters[name].hexdigest() != expected_hashes.get(name):
                    raise ValueError(f"{name} shard SHA-256 does not match source-derived bytes")
                if shard_counts[name] != expected_counts.get(name):
                    raise ValueError(f"{name} shard document count does not match source-derived records")

        source_stat_after = source.stat()
        if (
            (source_stat_after.st_dev, source_stat_after.st_ino, source_stat_after.st_size)
            != (source_stat_before.st_dev, source_stat_before.st_ino, source_stat_before.st_size)
            or _sha256_file(source) != source_digest
        ):
            raise RuntimeError("source corpus changed during v5 source-to-shard verification")
        return {
            "valid": True,
            "generation_id": manifest["generation_id"],
            "source_corpus_sha256": source_digest,
            "source_corpus_bytes": source_stat_after.st_size,
            "document_counts": shard_counts,
            "shard_sha256": {name: shard_digesters[name].hexdigest() for name in ("train", "validation", "test")},
            "source_provenance_verified": True,
            "source_provenance_sha256": provenance_digest.hexdigest(),
            "source_provenance_rows": provenance_rows,
            "group_aware_verified": True,
            "residual_allocation_verified": residual_replay is not None,
            "component_count": component_count,
            "largest_component_documents": largest_component,
        }
    finally:
        identity_spool.close()
        Path(db_name).unlink(missing_ok=True)


def verify_source_to_shards(
    corpus_path: str | Path,
    shard_dir: str | Path,
    *,
    generation_id: str | None = None,
) -> dict:
    source = Path(corpus_path)
    root = Path(shard_dir)
    pin_context = pin_generation(root, generation_id) if generation_id is not None else pin_current_generation(root)
    with pin_context as generation:
        manifest = _load_manifest(generation)
        if manifest.get("schema") == "adgi-native-corpus-shards-v5":
            return _verify_v5_source_to_shards(source, generation, manifest)
        if manifest.get("schema") != "adgi-native-corpus-shards-v4":
            raise ValueError("source-to-shard verification requires a v4 or v5 corpus manifest")

        source_stat_before = source.stat()
        source_digest = _sha256_file(source)
        if source_digest != manifest.get("source_corpus_sha256"):
            raise ValueError("source corpus SHA-256 does not match the shard manifest")
        if source_stat_before.st_size != manifest.get("source_corpus_bytes"):
            raise ValueError("source corpus byte length does not match the shard manifest")

        split = manifest.get("split")
        if not isinstance(split, dict) or split.get("method") != "sha256(NFC + whitespace-normalized UTF-8 bytes) modulo 10000":
            raise ValueError("source-to-shard split contract is unsupported")
        train_fraction = split.get("train_fraction")
        validation_fraction = split.get("validation_fraction")
        for value in (train_fraction, validation_fraction):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("source-to-shard split fractions are invalid")
        if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction + validation_fraction < 1):
            raise ValueError("source-to-shard split fractions are invalid")

        provenance_meta = manifest.get("source_provenance")
        provenance_handle = None
        provenance_rows = 0
        provenance_digest = hashlib.sha256()
        if provenance_meta is None and (generation / "source_provenance.jsonl").exists():
            raise ValueError("source provenance sidecar exists but its manifest binding is missing")
        if provenance_meta is not None:
            if not isinstance(provenance_meta, dict) or provenance_meta.get("file") != "source_provenance.jsonl":
                raise ValueError("source provenance sidecar metadata is invalid")
            provenance_path = generation / provenance_meta["file"]
            if not provenance_path.is_file() or _sha256_file(provenance_path) != provenance_meta.get("sha256"):
                raise ValueError("source provenance sidecar SHA-256 does not match the shard manifest")
            provenance_handle = provenance_path.open("rb")

        names = ("train", "validation", "test")
        handles = {name: (generation / f"{name}.jsonl").open("rb") for name in names}
        digesters = {name: hashlib.sha256() for name in names}
        counts = {name: 0 for name in names}
        try:
            records = _iter_source_records(
                source, chunk_size=65536, include_provenance=provenance_handle is not None
            )
            for record in records:
                if provenance_handle is not None:
                    document_id, _, digest_hex, _, raw_spool, provenance = record
                else:
                    _, _, digest_hex, _, raw_spool = record
                    document_id = None
                    provenance = None
                name = _independent_split_for_digest(digest_hex, train_fraction, validation_fraction)
                raw_spool.seek(0)
                while True:
                    block = raw_spool.read(65536)
                    if not block:
                        break
                    actual = handles[name].read(len(block))
                    if actual != block:
                        raise ValueError(f"{name} shard content or split membership differs from the source corpus")
                    digesters[name].update(actual)
                if provenance_handle is not None:
                    expected_provenance = (json.dumps(
                        {"document_id": document_id, **(provenance or {})},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ) + "\n").encode("utf-8")
                    actual_provenance = provenance_handle.readline()
                    if actual_provenance != expected_provenance:
                        raise ValueError("source provenance sidecar differs from source corpus metadata")
                    provenance_digest.update(actual_provenance)
                    provenance_rows += 1
                counts[name] += 1
            if provenance_handle is not None and provenance_handle.read(1):
                raise ValueError("source provenance sidecar contains extra rows")
            for name, handle in handles.items():
                if handle.read(1):
                    raise ValueError(f"{name} shard contains records not present in the source corpus")
        finally:
            for handle in handles.values():
                handle.close()
            if provenance_handle is not None:
                provenance_handle.close()

        source_stat_after = source.stat()
        if (
            (source_stat_after.st_dev, source_stat_after.st_ino, source_stat_after.st_size)
            != (source_stat_before.st_dev, source_stat_before.st_ino, source_stat_before.st_size)
            or _sha256_file(source) != source_digest
        ):
            raise RuntimeError("source corpus changed during source-to-shard verification")

        if provenance_handle is not None:
            if provenance_digest.hexdigest() != provenance_meta.get("sha256"):
                raise ValueError("source provenance sidecar digest does not match source-derived metadata")
            if provenance_rows != provenance_meta.get("document_rows"):
                raise ValueError("source provenance sidecar row count does not match source corpus")

        expected_hashes = manifest.get("shard_sha256")
        expected_counts = manifest.get("document_counts")
        for name in names:
            if digesters[name].hexdigest() != expected_hashes.get(name):
                raise ValueError(f"{name} shard SHA-256 does not match source-derived bytes")
            if counts[name] != expected_counts.get(name):
                raise ValueError(f"{name} shard document count does not match source-derived records")

        return {
            "valid": True,
            "generation_id": manifest["generation_id"],
            "source_corpus_sha256": source_digest,
            "source_corpus_bytes": source_stat_after.st_size,
            "document_counts": counts,
            "shard_sha256": {name: digesters[name].hexdigest() for name in names},
            "source_provenance_verified": provenance_handle is not None,
            "source_provenance_sha256": provenance_digest.hexdigest() if provenance_handle is not None else None,
            "source_provenance_rows": provenance_rows if provenance_handle is not None else None,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--shard-dir", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(verify_source_to_shards(args.corpus, args.shard_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
