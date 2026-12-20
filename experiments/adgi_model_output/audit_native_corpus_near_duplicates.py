"""Audit near-duplicate normalized documents using disk-backed byte shingles.

This is a candidate audit, not an automatic deduplicator. It deliberately keeps
near-duplicate documents in their original records and reports similarity plus
split assignment for human review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

from experiments.adgi_model_output.prepare_native_corpus_shards import (
    _iter_records,
    _split_for_digest,
)


def _iter_shingles(spool, size: int, *, chunk_size: int = 65536):
    if size < 2:
        raise ValueError("shingle_size must be at least two bytes")
    spool.seek(0)
    carry = b""
    while True:
        block = spool.read(chunk_size)
        if not block:
            break
        data = carry + block
        stop = len(data) - size + 1
        for offset in range(max(0, stop)):
            yield data[offset:offset + size]
        carry = data[max(0, len(data) - size + 1):]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_near_duplicates(
    corpus_path: str | Path,
    *,
    threshold: float = 0.85,
    shingle_size: int = 5,
    candidate_pair_limit: int = 250_000,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("threshold must be a finite number in (0, 1]")
    if isinstance(shingle_size, bool) or not isinstance(shingle_size, int) or shingle_size < 2:
        raise ValueError("shingle_size must be an integer of at least two")
    if isinstance(candidate_pair_limit, bool) or not isinstance(candidate_pair_limit, int) or candidate_pair_limit < 1:
        raise ValueError("candidate_pair_limit must be a positive integer")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction + validation_fraction < 1):
        raise ValueError("split fractions must be positive and sum to less than one")

    fd, db_name = tempfile.mkstemp(prefix="adgi-near-duplicate-", suffix=".sqlite")
    os.close(fd)
    db_path = Path(db_name)
    source = Path(corpus_path)
    document_count = 0
    try:
        source_stat_before = source.stat()
        source_digest = _sha256_file(source)
        with sqlite3.connect(db_path) as db:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("CREATE TABLE documents (doc INTEGER PRIMARY KEY, document_id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL, split TEXT NOT NULL, shingle_count INTEGER NOT NULL DEFAULT 0)")
            db.execute("CREATE TABLE shingles (doc INTEGER NOT NULL, shingle BLOB NOT NULL, PRIMARY KEY(doc, shingle))")
            db.execute("CREATE INDEX shingles_by_value ON shingles(shingle, doc)")
            for document_id, normalized, digest_hex, _, _ in _iter_records(source, chunk_size=65536):
                document_count += 1
                split = _split_for_digest(digest_hex, train_fraction, validation_fraction)
                try:
                    db.execute(
                        "INSERT INTO documents(doc, document_id, digest, split) VALUES (?, ?, ?, ?)",
                        (document_count, document_id, digest_hex, split),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate document_id: {document_id}") from exc
                shingle_count = 0
                for shingle in _iter_shingles(normalized, shingle_size):
                    cursor = db.execute(
                        "INSERT OR IGNORE INTO shingles(doc, shingle) VALUES (?, ?)",
                        (document_count, shingle),
                    )
                    shingle_count += cursor.rowcount
                db.execute(
                    "UPDATE documents SET shingle_count=? WHERE doc=?",
                    (shingle_count, document_count),
                )
                if document_count % 256 == 0:
                    db.commit()
            db.commit()

            # Exact normalized duplicates are already grouped by the shard preparer.
            query = """
                SELECT a.doc, b.doc, COUNT(*) AS shared
                FROM shingles AS sa
                JOIN shingles AS sb ON sb.shingle=sa.shingle AND sa.doc<sb.doc
                JOIN documents AS a ON a.doc=sa.doc
                JOIN documents AS b ON b.doc=sb.doc
                WHERE a.digest<>b.digest
                GROUP BY a.doc, b.doc
                HAVING shared * 1.0 >= ? * (a.shingle_count + b.shingle_count) / (1.0 + ?)
                ORDER BY a.doc, b.doc
                LIMIT ?
            """
            rows = db.execute(query, (float(threshold), float(threshold), candidate_pair_limit + 1)).fetchall()
            if len(rows) > candidate_pair_limit:
                raise RuntimeError(
                    "near-duplicate candidate-pair limit exceeded; refusing to emit an incomplete audit"
                )
            candidates = []
            for left_doc, right_doc, shared in rows:
                left = db.execute(
                    "SELECT document_id, split, shingle_count FROM documents WHERE doc=?",
                    (left_doc,),
                ).fetchone()
                right = db.execute(
                    "SELECT document_id, split, shingle_count FROM documents WHERE doc=?",
                    (right_doc,),
                ).fetchone()
                union = left[2] + right[2] - shared
                similarity = shared / union if union else 1.0
                if similarity + 1e-12 < threshold:
                    continue
                candidates.append({
                    "document_id_a": left[0],
                    "document_id_b": right[0],
                    "jaccard_similarity": round(similarity, 8),
                    "split_a": left[1],
                    "split_b": right[1],
                    "cross_split": left[1] != right[1],
                    "shared_shingles": shared,
                    "shingles_a": left[2],
                    "shingles_b": right[2],
                })

        source_stat_after = source.stat()
        if (
            (source_stat_after.st_dev, source_stat_after.st_ino, source_stat_after.st_size)
            != (source_stat_before.st_dev, source_stat_before.st_ino, source_stat_before.st_size)
            or _sha256_file(source) != source_digest
        ):
            raise RuntimeError("source corpus changed during near-duplicate audit")
        candidates.sort(key=lambda item: (-item["jaccard_similarity"], item["document_id_a"], item["document_id_b"]))
        return {
            "schema": "adgi-native-near-duplicate-audit-v1",
            "valid": True,
            "complete": True,
            "corpus_name": source.name,
            "document_count": document_count,
            "source_corpus_sha256": source_digest,
            "source_corpus_bytes": source_stat_after.st_size,
            "split_fractions": {
                "train": train_fraction,
                "validation": validation_fraction,
                "test": 1.0 - train_fraction - validation_fraction,
            },
            "normalization": "NFC plus whitespace normalization from normalized_identity_spool",
            "similarity": {
                "metric": "Jaccard over distinct fixed-width UTF-8 byte shingles",
                "shingle_size_bytes": shingle_size,
                "threshold": float(threshold),
                "candidate_pair_limit": candidate_pair_limit,
            },
            "candidate_pair_count": len(candidates),
            "cross_split_candidate_count": sum(item["cross_split"] for item in candidates),
            "candidates": candidates,
            "limitations": [
                "This is a near-duplicate candidate audit, not semantic equivalence detection.",
                "Byte shingles are language-agnostic but can be sensitive to edits and UTF-8 byte boundaries.",
                "Documents shorter than the shingle size have no shingles and cannot be compared.",
                "Source publisher identity and semantic source provenance are not inferred.",
                "Candidates require human review; no records are automatically removed or reassigned.",
            ],
        }
    finally:
        db_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--shingle-size", type=int, default=5)
    parser.add_argument("--candidate-pair-limit", type=int, default=250000)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    result = audit_near_duplicates(
        args.corpus,
        threshold=args.threshold,
        shingle_size=args.shingle_size,
        candidate_pair_limit=args.candidate_pair_limit,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, output)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in result.items() if key != "candidates"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
