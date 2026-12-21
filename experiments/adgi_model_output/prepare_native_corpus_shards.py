"""Prepare deterministic document-disjoint JSONL shards with disk-backed identities.

The source JSONL parser spools text and original records to disk. NFC plus
whitespace normalization is also disk-backed; SQLite stores only digest,
length, offsets, split labels, and document IDs. Hash matches are verified by
bounded chunk comparisons before documents are grouped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
import uuid
import warnings

from adgi.generation_lifecycle import exclusive_generation_lock
from adgi.native_corpus_grouping import DiskBackedDocumentGroups, IDENTITY_FIELDS, IDENTITY_ALGORITHM
from adgi.native_corpus_residual_sqlite import assign_sqlite_components

from adgi.streaming_jsonl import iter_document_text_spools
from adgi.streaming_normalization import normalized_identity_spool


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _split_for_digest(digest_hex: str, train_fraction: float, validation_fraction: float) -> str:
    value = int.from_bytes(bytes.fromhex(digest_hex)[:8], "big") % 10_000
    if value < int(train_fraction * 10_000):
        return "train"
    if value < int((train_fraction + validation_fraction) * 10_000):
        return "validation"
    return "test"


def _spools_equal(left, right, right_offset: int, byte_length: int, *, chunk_size: int = 65536) -> bool:
    left.seek(0)
    right.seek(right_offset)
    remaining = byte_length
    while remaining:
        size = min(chunk_size, remaining)
        a = left.read(size)
        b = right.read(size)
        if len(a) != size or len(b) != size or a != b:
            return False
        remaining -= size
    return True


def _resolve_identity(db, identity_file, normalized_spool, digest_hex: str,
                      byte_length: int, train_fraction: float,
                      validation_fraction: float, *, insert: bool):
    rows = db.execute(
        "SELECT byte_offset, split FROM content_groups WHERE digest = ? AND byte_length = ?",
        (digest_hex, byte_length),
    ).fetchall()
    for offset, split in rows:
        if _spools_equal(normalized_spool, identity_file, offset, byte_length):
            return split, False
    if not insert:
        raise RuntimeError("normalized content identity disappeared during shard generation")
    identity_file.seek(0, os.SEEK_END)
    offset = identity_file.tell()
    normalized_spool.seek(0)
    remaining = byte_length
    while remaining:
        block = normalized_spool.read(min(65536, remaining))
        if not block:
            raise RuntimeError("normalized identity spool ended before its declared byte length")
        identity_file.write(block)
        remaining -= len(block)
    split = _split_for_digest(digest_hex, train_fraction, validation_fraction)
    db.execute(
        "INSERT INTO content_groups(digest, byte_length, byte_offset, split) VALUES (?, ?, ?, ?)",
        (digest_hex, byte_length, offset, split),
    )
    return split, True




def _resolve_content_group(db, identity_file, normalized_spool, digest_hex: str,
                           byte_length: int, document_id: str,
                           groups: DiskBackedDocumentGroups, *, insert: bool) -> bool:
    """Connect exact normalized-content duplicates without trusting digest alone."""
    # Iterate the collision bucket from SQLite; never materialize every candidate
    # row in Python, since adversarial/repetitive corpora can make it very large.
    rows = db.execute(
        "SELECT byte_offset, representative_document_id FROM content_groups "
        "WHERE digest = ? AND byte_length = ? ORDER BY byte_offset",
        (digest_hex, byte_length),
    )
    for offset, representative_id in rows:
        if _spools_equal(normalized_spool, identity_file, offset, byte_length):
            groups.union(document_id, representative_id)
            return False
    if not insert:
        raise RuntimeError("normalized content identity disappeared during group-aware shard generation")
    identity_file.seek(0, os.SEEK_END)
    offset = identity_file.tell()
    normalized_spool.seek(0)
    remaining = byte_length
    while remaining:
        block = normalized_spool.read(min(65536, remaining))
        if not block:
            raise RuntimeError("normalized identity spool ended before its declared byte length")
        identity_file.write(block)
        remaining -= len(block)
    db.execute(
        "INSERT INTO content_groups(digest, byte_length, byte_offset, representative_document_id) "
        "VALUES (?, ?, ?, ?)",
        (digest_hex, byte_length, offset, document_id),
    )
    return True


def _assign_component_splits(
    db, groups, train_fraction: float, validation_fraction: float, *,
    residual_aware: bool = False, byte_balance_weight: float = 0.5,
    residual_digest_strategy: str = "batched",
):
    """Persist component-level assignments; residual mode remains disk-backed."""
    groups.compress_all()
    if residual_aware:
        db.execute(
            "CREATE TABLE component_stats (component_id TEXT PRIMARY KEY, "
            "document_count INTEGER NOT NULL, byte_count INTEGER NOT NULL)"
        )
        db.execute(
            "INSERT INTO component_stats(component_id, document_count, byte_count) "
            "SELECT n.parent_id, COUNT(*), SUM(s.byte_count) "
            "FROM corpus_group_nodes n JOIN document_sizes s ON s.document_id = n.document_id "
            "GROUP BY n.parent_id"
        )
        stats = assign_sqlite_components(
            db, train_fraction=train_fraction, validation_fraction=validation_fraction,
            byte_balance_weight=byte_balance_weight,
            digest_strategy=residual_digest_strategy,
        )
        return stats["component_count"], stats["largest_component_documents"], stats["component_document_counts"], stats

    db.execute(
        "CREATE TABLE document_splits (document_id TEXT PRIMARY KEY, split TEXT NOT NULL, "
        "component_sha256 TEXT NOT NULL, component_size INTEGER NOT NULL)"
    )
    component_count = 0
    largest_component = 0
    for root in groups.iter_component_roots():
        component_digest, component_size = groups.component_digest(root)
        split = _split_for_digest(component_digest, train_fraction, validation_fraction)
        db.execute(
            "INSERT INTO document_splits(document_id, split, component_sha256, component_size) "
            "SELECT document_id, ?, ?, ? FROM corpus_group_nodes "
            "WHERE parent_id = ? OR document_id = ?",
            (split, component_digest, component_size, root, root),
        )
        component_count += 1
        largest_component = max(largest_component, component_size)
    counts = {
        name: db.execute("SELECT COUNT(*) FROM document_splits WHERE split = ?", (name,)).fetchone()[0]
        for name in ("train", "validation", "test")
    }
    if any(value == 0 for value in counts.values()):
        raise ValueError("group-aware split did not populate all partitions; use a larger corpus or adjust fractions")
    return component_count, largest_component, counts, None


def _iter_records(path: Path, *, chunk_size: int, include_provenance: bool = False):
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
            # raw_spool remains alive while the yielded record is consumed.
            raw_spool.close()


def prepare_shards(
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    json_chunk_size: int = 65536,
    split_strategy: str = "content_hash",
    byte_balance_weight: float = 0.5,
    residual_digest_strategy: str = "batched",
) -> dict:
    if split_strategy not in ("content_hash", "group_aware", "group_aware_residual"):
        raise ValueError("split_strategy must be 'content_hash', 'group_aware', or 'group_aware_residual'")
    if residual_digest_strategy not in ("legacy_per_component", "batched"):
        raise ValueError("residual_digest_strategy must be 'legacy_per_component' or 'batched'")
    if split_strategy != "group_aware_residual" and residual_digest_strategy != "batched":
        raise ValueError("non-default residual digest strategy is only valid for group_aware_residual")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("split fractions must be positive and sum to less than one")
    source = Path(corpus_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    generations = output / "generations"
    generations.mkdir(exist_ok=True)
    generation_id = f"generation-{uuid.uuid4().hex}"
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=generations))
    fd, db_name = tempfile.mkstemp(prefix="adgi-split-", suffix=".sqlite", dir=output)
    os.close(fd)
    db_path = Path(db_name)
    identity_file = tempfile.TemporaryFile(mode="w+b")
    temp_paths = {}
    pointer_tmp = None
    generation_dir = None
    published = False
    counts = {name: 0 for name in ("train", "validation", "test")}
    digesters = {name: hashlib.sha256() for name in counts}
    phase_timings = {}
    try:
        phase_started = time.perf_counter()
        source_stat_before = source.stat()
        source_corpus_sha256 = _sha256_file(source)
        phase_timings["source_initial_fingerprint"] = time.perf_counter() - phase_started
        with sqlite3.connect(db_path) as db:
            db.execute(
                "CREATE TABLE content_groups (digest TEXT NOT NULL, byte_length INTEGER NOT NULL, "
                "byte_offset INTEGER NOT NULL, split TEXT, representative_document_id TEXT, "
                "PRIMARY KEY(digest, byte_length, byte_offset))"
            )
            db.execute("CREATE INDEX content_digest_length ON content_groups(digest, byte_length)")
            db.execute("CREATE TABLE document_ids (document_id TEXT PRIMARY KEY)")
            groups = DiskBackedDocumentGroups(db) if split_strategy in ("group_aware", "group_aware_residual") else None
            unique_count = 0

            # Pass 1: persist compact identities; normalized bytes remain in a disk spool.
            if split_strategy in ("group_aware", "group_aware_residual"):
                if split_strategy == "group_aware_residual":
                    db.execute("CREATE TABLE document_sizes (document_id TEXT PRIMARY KEY, byte_count INTEGER NOT NULL CHECK(byte_count > 0))")
                phase_started = time.perf_counter()
                source_records = _iter_records(source, chunk_size=json_chunk_size, include_provenance=True)
                for document_id, normalized, digest_hex, byte_length, raw_spool, provenance in source_records:
                    try:
                        db.execute("INSERT INTO document_ids(document_id) VALUES (?)", (document_id,))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"duplicate document_id: {document_id}") from exc
                    groups.add_document(document_id)
                    if split_strategy == "group_aware_residual":
                        raw_spool.seek(0, os.SEEK_END)
                        raw_size = raw_spool.tell()
                        raw_spool.seek(0)
                        db.execute("INSERT INTO document_sizes(document_id, byte_count) VALUES (?, ?)", (document_id, raw_size))
                    for field in IDENTITY_FIELDS:
                        value = (provenance or {}).get(field)
                        if value is not None:
                            if not isinstance(value, str) or not value.strip():
                                raise ValueError(f"provenance identity {field} must be a non-empty string or null")
                            groups.connect_identity(field, value, document_id)
                    inserted = _resolve_content_group(
                        db, identity_file, normalized, digest_hex, byte_length,
                        document_id, groups, insert=True,
                    )
                    unique_count += int(inserted)
                if unique_count < 3:
                    raise ValueError("at least three distinct normalized document contents are required")
                phase_timings["pass1_ingest_and_grouping"] = time.perf_counter() - phase_started
                if unique_count < 3:
                    raise ValueError("at least three distinct normalized document contents are required")
                phase_started = time.perf_counter()
                component_count, largest_component, component_counts, residual_stats = _assign_component_splits(
                    db, groups, train_fraction, validation_fraction,
                    residual_aware=(split_strategy == "group_aware_residual"),
                    byte_balance_weight=byte_balance_weight,
                    residual_digest_strategy=residual_digest_strategy,
                )
                phase_timings["component_assignment_and_digest"] = time.perf_counter() - phase_started
            else:
                for document_id, normalized, digest_hex, byte_length, raw_spool in _iter_records(
                    source, chunk_size=json_chunk_size
                ):
                    try:
                        db.execute("INSERT INTO document_ids(document_id) VALUES (?)", (document_id,))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"duplicate document_id: {document_id}") from exc
                    _, inserted = _resolve_identity(
                        db, identity_file, normalized, digest_hex, byte_length,
                        train_fraction, validation_fraction, insert=True,
                    )
                    unique_count += int(inserted)
                residual_stats = None
                if unique_count < 3:
                    raise ValueError("at least three distinct normalized document contents are required")
                populated = {row[0] for row in db.execute("SELECT DISTINCT split FROM content_groups")}
                if populated != set(counts):
                    raise ValueError("hash split did not populate all partitions; use a larger corpus or adjust fractions")
            if unique_count < 3:
                raise ValueError("at least three distinct normalized document contents are required")
            if _sha256_file(source) != source_corpus_sha256:
                raise RuntimeError("source corpus changed during shard preparation")

            for name in counts:
                fd, temp_name = tempfile.mkstemp(prefix=f".{name}-", suffix=".jsonl.tmp", dir=staging_dir)
                os.close(fd)
                temp_paths[name] = Path(temp_name)
            handles = {name: temp_paths[name].open("wb") for name in counts}
            try:
                # Pass 2: recompute identities and emit original source bytes unchanged.
                phase_started = time.perf_counter()
                provenance_path = staging_dir / "source_provenance.jsonl"
                provenance_hasher = hashlib.sha256()
                provenance_rows = 0
                provenance_identity_rows = 0
                with provenance_path.open("wb") as provenance_handle:
                    for document_id, normalized, digest_hex, byte_length, raw_spool, provenance in _iter_records(
                        source, chunk_size=json_chunk_size, include_provenance=True
                    ):
                        if split_strategy in ("group_aware", "group_aware_residual"):
                            row = db.execute(
                                "SELECT split FROM document_splits WHERE document_id = ?", (document_id,)
                            ).fetchone()
                            if row is None:
                                raise RuntimeError("document has no group-aware split assignment")
                            name = row[0]
                        else:
                            name, inserted = _resolve_identity(
                                db, identity_file, normalized, digest_hex, byte_length,
                                train_fraction, validation_fraction, insert=False,
                            )
                        raw_spool.seek(0)
                        while True:
                            block = raw_spool.read(65536)
                            if not block:
                                break
                            handles[name].write(block)
                            digesters[name].update(block)
                        provenance_row = {"document_id": document_id, **(provenance or {})}
                        provenance_bytes = (json.dumps(provenance_row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                        provenance_handle.write(provenance_bytes)
                        provenance_hasher.update(provenance_bytes)
                        provenance_rows += 1
                        provenance_identity_rows += int(bool(provenance))
                        counts[name] += 1
                    provenance_handle.flush()
                    os.fsync(provenance_handle.fileno())
                phase_timings["pass2_shard_and_provenance_write"] = time.perf_counter() - phase_started
            finally:
                for handle in handles.values():
                    handle.close()

        source_stat_after = source.stat()
        source_identity_before = (source_stat_before.st_dev, source_stat_before.st_ino, source_stat_before.st_size)
        source_identity_after = (source_stat_after.st_dev, source_stat_after.st_ino, source_stat_after.st_size)
        if source_identity_after != source_identity_before or _sha256_file(source) != source_corpus_sha256:
            raise RuntimeError("source corpus changed during shard preparation")

        # Build a complete immutable generation before changing the active pointer.
        for name, temp_path in temp_paths.items():
            os.replace(temp_path, staging_dir / f"{name}.jsonl")
        manifest = {
            "schema": "adgi-native-corpus-shards-v5" if split_strategy in ("group_aware", "group_aware_residual") else "adgi-native-corpus-shards-v4",
            "source_name": source.name,
            "source_corpus_sha256": source_corpus_sha256,
            "source_corpus_bytes": source_stat_before.st_size,
            "unique_normalized_content_groups": unique_count,
            "document_counts": counts,
            "shard_sha256": {name: digesters[name].hexdigest() for name in counts},
            "source_provenance": {
                "file": "source_provenance.jsonl",
                "sha256": provenance_hasher.hexdigest(),
                "document_rows": provenance_rows,
                "rows_with_identity": provenance_identity_rows,
                "identity_fields": ["source_document_id", "document_family_id", "canonical_url"],
            },
            "split": {
                "method": ("smallest-seed largest-first multidimensional residual allocation with deterministic local and bounded pairwise-swap refinement over indivisible connected components" if residual_stats else ("sha256(connected-component document IDs) modulo 10000" if split_strategy == "group_aware" else "sha256(NFC + whitespace-normalized UTF-8 bytes) modulo 10000")),
                "algorithm": residual_stats["algorithm"] if residual_stats else (IDENTITY_ALGORITHM if split_strategy == "group_aware" else "content-hash-v1"),
                "component_count": component_count if split_strategy in ("group_aware", "group_aware_residual") else None,
                "largest_component_documents": largest_component if split_strategy in ("group_aware", "group_aware_residual") else None,
                "component_document_counts": component_counts if split_strategy in ("group_aware", "group_aware_residual") else None,
                "identity_fields": list(IDENTITY_FIELDS) if split_strategy in ("group_aware", "group_aware_residual") else [],
                "identity_value_policy": "trim outer whitespace; exact case-sensitive comparison; no URL canonicalization" if split_strategy in ("group_aware", "group_aware_residual") else None,
                "content_group_policy": "NFC + whitespace-normalized UTF-8 bytes; digest and length index candidates; exact bytes compared before union" if split_strategy in ("group_aware", "group_aware_residual") else None,
                "component_digest_encoding": "sorted UTF-8 document IDs; each prefixed by 8-byte unsigned big-endian byte length" if split_strategy in ("group_aware", "group_aware_residual") else None,
                "residual_allocation": residual_stats,
                "train_fraction": train_fraction,
                "validation_fraction": validation_fraction,
                "test_fraction": 1.0 - train_fraction - validation_fraction,
                "duplicate_policy": "digest and byte length index candidates; exact normalized bytes are compared before grouping",
            },
            "limitations": [
                *(["Near-duplicate and source-provenance leakage are not detected."] if split_strategy == "content_hash" else ["Semantic near-duplicates and identities absent from source metadata are not detected."]),
                "Unicode normalization fails closed when a combining segment exceeds the configured safety limit.",
                "Legacy top-level shard files are compatibility mirrors; readers using CURRENT are protected from mixed-generation reads.",
            ],
            "generation_id": generation_id,
            "runtime_diagnostics": {
                "stage_seconds": phase_timings,
                "residual_allocator_phase_seconds": (residual_stats or {}).get("phase_seconds"),
            },
        }
        manifest_tmp = staging_dir / "manifest.json"
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in staging_dir.iterdir():
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
        try:
            staging_fd = os.open(staging_dir, os.O_RDONLY)
            try:
                os.fsync(staging_fd)
            finally:
                os.close(staging_fd)
        except OSError:
            pass
        with exclusive_generation_lock(output):
            generation_dir = generations / generation_id
            os.replace(staging_dir, generation_dir)
            # This marker is created under the same lifecycle lock as CURRENT.
            # Its mtime records publication order and is not changed by readers
            # creating or removing their .leases directory.
            published_marker = generation_dir / ".published"
            with published_marker.open("x", encoding="ascii") as marker:
                marker.write(str(__import__("time").time_ns()) + "\n")
                marker.flush()
                os.fsync(marker.fileno())
            try:
                generations_fd = os.open(generations, os.O_RDONLY)
                try:
                    os.fsync(generations_fd)
                finally:
                    os.close(generations_fd)
            except OSError:
                pass
            pointer_tmp = output / f".CURRENT.{uuid.uuid4().hex}.tmp"
            with pointer_tmp.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(generation_id + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            # Serialize generation finalization, pointer publication, and mirrors as one
            # lifecycle transaction. Legacy flat-file readers can still observe an interrupted
            # mirror refresh after a crash; canonical readers must resolve CURRENT.
            # Commit the canonical generation first. If this atomic replace fails,
            # compatibility mirrors remain untouched and the generation is cleaned.
            os.replace(pointer_tmp, output / "CURRENT")
            published = True
            try:
                directory_fd = os.open(output, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
            # Mirrors are non-authoritative. A mirror I/O failure must not make
            # callers believe the already-published canonical generation rolled back.
            try:
                for name in (*counts.keys(), "manifest"):
                    source_path = generation_dir / (f"{name}.jsonl" if name != "manifest" else "manifest.json")
                    fd, mirror_tmp_name = tempfile.mkstemp(prefix=f".{name}-mirror-", suffix=".tmp", dir=output)
                    os.close(fd)
                    mirror_tmp = Path(mirror_tmp_name)
                    try:
                        shutil.copyfile(source_path, mirror_tmp)
                        os.replace(mirror_tmp, output / (f"{name}.jsonl" if name != "manifest" else "manifest.json"))
                    finally:
                        mirror_tmp.unlink(missing_ok=True)
            except OSError as exc:
                warnings.warn(
                    f"canonical corpus generation {generation_id} is active, "
                    f"but compatibility mirrors could not be fully refreshed: {exc}",
                    RuntimeWarning,
                )

        return manifest
    finally:
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        identity_file.close()
        db_path.unlink(missing_ok=True)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        # A failure can be delivered after os.replace(CURRENT) has taken
        # effect but before the next Python statement sets published.
        # A still-existing pointer temp proves os.replace(CURRENT) did not
        # consume it. Only that pre-publication case is safe to clean directly.
        # Once the temp has disappeared, replacement may have succeeded even if
        # another publisher has since advanced CURRENT; retain the generation
        # and let lease-aware GC reclaim it later.
        if (
            generation_dir is not None
            and not published
            and generation_dir.exists()
            and pointer_tmp is not None
            and pointer_tmp.exists()
        ):
            try:
                with exclusive_generation_lock(output):
                    current_pointer = output / "CURRENT"
                    current_generation = None
                    if current_pointer.is_file() and not current_pointer.is_symlink():
                        current_generation = current_pointer.read_text(encoding="utf-8").strip()
                    if current_generation != generation_dir.name:
                        shutil.rmtree(generation_dir)
            except (OSError, ValueError):
                pass
        if pointer_tmp is not None:
            pointer_tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--split-strategy", choices=("content_hash", "group_aware", "group_aware_residual"), default="content_hash")
    parser.add_argument("--byte-balance-weight", type=float, default=0.5)
    args = parser.parse_args(argv)
    import json
    result = prepare_shards(
        args.corpus, args.output_dir,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        split_strategy=args.split_strategy,
        byte_balance_weight=args.byte_balance_weight,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
