"""Prepare deterministic document-disjoint JSONL shards with disk-backed identities.

The source JSONL parser spools text and original records to disk. NFC plus
whitespace normalization is also disk-backed; SQLite stores only digest,
length, offsets, split labels, and document IDs. Hash matches are verified by
bounded chunk comparisons before documents are grouped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile

from adgi.streaming_jsonl import iter_document_text_spools
from adgi.streaming_normalization import normalized_identity_spool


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


def _find_identity(db, identity_file, digest_hex: str, byte_length: int):
    rows = db.execute(
        "SELECT byte_offset, split FROM content_groups WHERE digest = ? AND byte_length = ?",
        (digest_hex, byte_length),
    )
    for offset, split in rows:
        # Digest and length are an index, not proof of equality.
        if _spools_equal(identity_file, identity_file, offset, byte_length):
            return split
    return None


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


def _iter_records(path: Path, *, chunk_size: int):
    for record in iter_document_text_spools(path, chunk_size=chunk_size, include_raw=True):
        document_id, text_spool, scalar_count, raw_spool = record
        try:
            normalized, digest_hex, byte_length = normalized_identity_spool(text_spool)
            try:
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
) -> dict:
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("split fractions must be positive and sum to less than one")
    source = Path(corpus_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fd, db_name = tempfile.mkstemp(prefix="adgi-split-", suffix=".sqlite", dir=output)
    os.close(fd)
    db_path = Path(db_name)
    identity_file = tempfile.TemporaryFile(mode="w+b")
    temp_paths = {}
    counts = {name: 0 for name in ("train", "validation", "test")}
    digesters = {name: hashlib.sha256() for name in counts}
    try:
        with sqlite3.connect(db_path) as db:
            db.execute(
                "CREATE TABLE content_groups (digest TEXT NOT NULL, byte_length INTEGER NOT NULL, "
                "byte_offset INTEGER NOT NULL, split TEXT NOT NULL, "
                "PRIMARY KEY(digest, byte_length, byte_offset))"
            )
            db.execute("CREATE INDEX content_digest_length ON content_groups(digest, byte_length)")
            db.execute("CREATE TABLE document_ids (document_id TEXT PRIMARY KEY)")
            unique_count = 0

            # Pass 1: store only compact identity metadata; normalized bytes live in a spool file.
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
            if unique_count < 3:
                raise ValueError("at least three distinct normalized document contents are required")
            populated = {row[0] for row in db.execute("SELECT DISTINCT split FROM content_groups")}
            if populated != set(counts):
                raise ValueError("hash split did not populate all partitions; use a larger corpus or adjust fractions")

            for name in counts:
                fd, temp_name = tempfile.mkstemp(prefix=f".{name}-", suffix=".jsonl.tmp", dir=output)
                os.close(fd)
                temp_paths[name] = Path(temp_name)
            handles = {name: temp_paths[name].open("wb") for name in counts}
            try:
                # Pass 2: recompute identities and emit original source bytes unchanged.
                for document_id, normalized, digest_hex, byte_length, raw_spool in _iter_records(
                    source, chunk_size=json_chunk_size
                ):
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
                    counts[name] += 1
            finally:
                for handle in handles.values():
                    handle.close()

        # Publish only after every shard has been fully written and closed.
        for name, temp_path in temp_paths.items():
            os.replace(temp_path, output / f"{name}.jsonl")
        manifest = {
            "schema": "adgi-native-corpus-shards-v2",
            "source_name": source.name,
            "unique_normalized_content_groups": unique_count,
            "document_counts": counts,
            "shard_sha256": {name: digesters[name].hexdigest() for name in counts},
            "split": {
                "method": "sha256(NFC + whitespace-normalized UTF-8 bytes) modulo 10000",
                "train_fraction": train_fraction,
                "validation_fraction": validation_fraction,
                "test_fraction": 1.0 - train_fraction - validation_fraction,
                "duplicate_policy": "digest and byte length index candidates; exact normalized bytes are compared before grouping",
            },
            "limitations": [
                "Near-duplicate and source-provenance leakage are not detected.",
                "Unicode normalization fails closed when a combining segment exceeds the configured safety limit.",
                "Publication replaces completed shard files one by one; crash-atomic multi-file generation switching is not yet implemented.",
            ],
        }
        manifest_tmp = output / ".manifest.json.tmp"
        manifest_tmp.write_text(__import__("json").dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
        os.replace(manifest_tmp, output / "manifest.json")
        return manifest
    finally:
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        identity_file.close()
        db_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    import json
    result = prepare_shards(
        args.corpus, args.output_dir,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
