"""Prepare deterministic document-disjoint JSONL shards using disk-backed deduplication.

This is a streaming preprocessing stage, not a streaming trainer. It stores
normalized document identities in SQLite and writes original records to
train/validation/test shards without retaining the corpus in RAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unicodedata


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def _split_for(normalized: str, train_fraction: float, validation_fraction: float) -> str:
    value = int.from_bytes(hashlib.sha256(normalized.encode("utf-8")).digest()[:8], "big") % 10_000
    if value < int(train_fraction * 10_000):
        return "train"
    if value < int((train_fraction + validation_fraction) * 10_000):
        return "validation"
    return "test"


def _records(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            doc_id, text = row.get("document_id"), row.get("text")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"line {line_number} document_id must be non-empty text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"line {line_number} text must be non-empty text")
            yield row, _normalized(text)


def prepare_shards(
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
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
    temp_paths = {}
    counts = {name: 0 for name in ("train", "validation", "test")}
    digesters = {name: hashlib.sha256() for name in counts}
    try:
        with sqlite3.connect(db_path) as db:
            db.execute("CREATE TABLE content_groups (normalized TEXT PRIMARY KEY, split TEXT NOT NULL)")
            db.execute("CREATE TABLE document_ids (document_id TEXT PRIMARY KEY)")
            # First pass: retain only unique normalized content identities on disk.
            unique_count = 0
            for row, normalized in _records(source):
                doc_id = row["document_id"]
                try:
                    db.execute("INSERT INTO document_ids(document_id) VALUES (?)", (doc_id,))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate document_id: {doc_id}") from exc
                split = _split_for(normalized, train_fraction, validation_fraction)
                cursor = db.execute(
                    "INSERT OR IGNORE INTO content_groups(normalized, split) VALUES (?, ?)",
                    (normalized, split),
                )
                unique_count += cursor.rowcount
            if unique_count < 3:
                raise ValueError("at least three distinct normalized document contents are required")
            populated = {row[0] for row in db.execute("SELECT DISTINCT split FROM content_groups")}
            if populated != set(counts):
                raise ValueError("hash split did not populate all partitions; use a larger corpus or adjust fractions")

            for name in counts:
                fd, temp_name = tempfile.mkstemp(prefix=f".{name}-", suffix=".jsonl.tmp", dir=output)
                os.close(fd)
                temp_paths[name] = Path(temp_name)
            handles = {name: temp_paths[name].open("w", encoding="utf-8", newline="\n") for name in counts}
            try:
                # Second pass: stream source records into their fixed content group.
                for row, normalized in _records(source):
                    split_row = db.execute(
                        "SELECT split FROM content_groups WHERE normalized = ?", (normalized,)
                    ).fetchone()
                    if split_row is None:
                        raise RuntimeError("content identity disappeared during shard generation")
                    name = split_row[0]
                    encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                    handles[name].write(encoded)
                    digesters[name].update(encoded.encode("utf-8"))
                    counts[name] += 1
            finally:
                for handle in handles.values():
                    handle.close()

        for name, temp_path in temp_paths.items():
            os.replace(temp_path, output / f"{name}.jsonl")
        manifest = {
            "schema": "adgi-native-corpus-shards-v1",
            "source_name": source.name,
            "unique_normalized_content_groups": unique_count,
            "document_counts": counts,
            "shard_sha256": {name: digesters[name].hexdigest() for name in counts},
            "split": {
                "method": "sha256(NFC + whitespace-normalized full document content) modulo 10000",
                "train_fraction": train_fraction,
                "validation_fraction": validation_fraction,
                "test_fraction": 1.0 - train_fraction - validation_fraction,
                "duplicate_policy": "exact normalized duplicate documents always share one partition",
            },
            "limitations": [
                "Near-duplicate and source-provenance leakage are not detected.",
                "Hash assignment can yield an empty partition for small corpora; preparation fails closed.",
                "The downstream baseline trainer still loads examples into memory; these shards prepare data but do not make training streaming.",
            ],
        }
        manifest_tmp = output / ".manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(manifest_tmp, output / "manifest.json")
        return manifest
    finally:
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        db_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    result = prepare_shards(
        args.corpus, args.output_dir,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
