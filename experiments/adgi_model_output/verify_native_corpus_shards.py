"""Independently verify that prepared shards are an exact split of a source JSONL corpus.

The verifier streams the original corpus and compares every original record byte-for-byte
against the corresponding immutable shard. It does not materialize the corpus in memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from adgi.generation_lifecycle import pin_current_generation, pin_generation
from experiments.adgi_model_output.prepare_native_corpus_shards import (
    _iter_records,
    _split_for_digest,
)
from experiments.adgi_model_output.train_native_code_lm_streaming import _load_manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
        if manifest.get("schema") != "adgi-native-corpus-shards-v4":
            raise ValueError("source-to-shard verification requires a v4 corpus manifest")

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
            records = _iter_records(
                source, chunk_size=65536, include_provenance=provenance_handle is not None
            )
            for record in records:
                if provenance_handle is not None:
                    document_id, _, digest_hex, _, raw_spool, provenance = record
                else:
                    _, _, digest_hex, _, raw_spool = record
                    document_id = None
                    provenance = None
                name = _split_for_digest(digest_hex, train_fraction, validation_fraction)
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
