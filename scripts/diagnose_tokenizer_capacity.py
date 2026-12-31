#!/usr/bin/env python3
"""Measure byte-BPE vocabulary capacity without fitting on validation documents."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
import sys

REPOSITORY_ROOT = str(Path(__file__).resolve().parents[1])
if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

from adgi.native_data import corpus_fingerprint, load_text_documents, split_text_documents
from adgi.native_pretrain import _build_tokenizer_corpus, _language_bucket
from adgi.native_tokenizer import ByteBPETokenizer


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _encode_fast(tokenizer, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
    """Heap-based BPE encoding equivalent to the reference rank-by-rank encoder.

    The production encoder scans the entire token sequence once per merge. That
    is prohibitively expensive when measuring a 4K vocabulary over the full
    corpus. This local encoder applies the same lowest-rank-first merge order
    with linked neighbors and a priority queue.
    """
    tokens = [byte + 4 for byte in text.encode("utf-8")]
    count = len(tokens)
    if count:
        previous = [index - 1 for index in range(count)]
        following = [index + 1 for index in range(count)]
        alive = [True] * count
        ranks = tokenizer._merge_rank
        heap = []

        def push_pair(left: int) -> None:
            right = following[left]
            if right < count:
                rank = ranks.get((tokens[left], tokens[right]))
                if rank is not None:
                    heapq.heappush(heap, (rank, left))

        for index in range(count - 1):
            push_pair(index)

        while heap:
            rank, left = heapq.heappop(heap)
            if not alive[left]:
                continue
            right = following[left]
            if right >= count or not alive[right]:
                continue
            if ranks.get((tokens[left], tokens[right])) != rank:
                continue
            tokens[left] = tokenizer.BASE_VOCAB_SIZE + rank
            alive[right] = False
            next_right = following[right]
            following[left] = next_right
            if next_right < count:
                previous[next_right] = left
            left_neighbor = previous[left]
            if left_neighbor >= 0:
                push_pair(left_neighbor)
            if next_right < count:
                push_pair(left)

        merged = []
        index = 0
        while index < count:
            if alive[index]:
                merged.append(tokens[index])
            index = following[index] if alive[index] else following[index]
        tokens = merged

    if add_bos:
        tokens.insert(0, tokenizer.BOS)
    if add_eos:
        tokens.append(tokenizer.EOS)
    return tokens


def _bucket_metrics(documents, tokenizer, seq_len: int) -> dict:
    buckets = defaultdict(list)
    for document in documents:
        buckets[_language_bucket(document.text)].append(document)
    result = {}
    for language in ("zh", "en", "other"):
        docs = buckets.get(language, [])
        byte_count = char_count = token_count = 0
        lengths = []
        block_lengths = []
        round_trip_failures = 0
        for document in docs:
            raw_bytes = document.text.encode("utf-8")
            ids = _encode_fast(tokenizer, document.text, add_bos=True, add_eos=True)
            try:
                decoded = tokenizer.decode(ids, errors="strict")
            except UnicodeDecodeError:
                round_trip_failures += 1
            else:
                if decoded != document.text:
                    round_trip_failures += 1
            byte_count += len(raw_bytes)
            char_count += len(document.text)
            token_count += len(ids) - 2
            content_length = len(ids) - 2
            lengths.append(content_length)
            remaining = content_length
            while remaining > 0:
                block_lengths.append(min(seq_len - 1, remaining))
                remaining -= seq_len - 1
        result[language] = {
            "document_count": len(docs),
            "utf8_bytes": byte_count,
            "unicode_characters": char_count,
            "content_tokens": token_count,
            "bytes_per_token": byte_count / token_count if token_count else None,
            "characters_per_token": char_count / token_count if token_count else None,
            "tokens_per_character": token_count / char_count if char_count else None,
            "compression_ratio_bytes_per_token": byte_count / token_count if token_count else None,
            "document_token_length": {
                "mean": statistics.fmean(lengths) if lengths else None,
                "median": statistics.median(lengths) if lengths else None,
                "p95": _percentile(lengths, 0.95),
            },
            "sequence_block_length": {
                "mean": statistics.fmean(block_lengths) if block_lengths else None,
                "median": statistics.median(block_lengths) if block_lengths else None,
                "p95": _percentile(block_lengths, 0.95),
                "block_count": len(block_lengths),
            },
            "strict_round_trip_failures": round_trip_failures,
        }
    return result


def run_diagnostic(data: str, output: str, *, vocab_sizes: list[int],
                   sample_bytes: int, seed: int, validation_fraction: float,
                   seq_len: int) -> dict:
    documents = load_text_documents(data)
    train_docs, validation_docs = split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    train_ids = {doc.document_id for doc in train_docs}
    validation_ids = {doc.document_id for doc in validation_docs}
    if train_ids & validation_ids:
        raise RuntimeError("train/validation document leakage detected")
    # Only training documents are passed to the tokenizer sampler and trainer.
    samples = _build_tokenizer_corpus(
        train_docs, include_context=False, max_bytes=sample_bytes, seed=seed
    )
    sample_digest_builder = hashlib.sha256()
    actual_sample_bytes = 0
    for sample in samples:
        encoded_sample = sample.encode("utf-8")
        actual_sample_bytes += len(encoded_sample)
        sample_digest_builder.update(len(encoded_sample).to_bytes(8, "big"))
        sample_digest_builder.update(encoded_sample)
    sample_digest = sample_digest_builder.hexdigest()
    report = {
        "schema": "adgi-tokenizer-capacity-diagnostic-v1",
        "corpus_document_count": len(documents),
        "train_document_count": len(train_docs),
        "validation_document_count": len(validation_docs),
        "train_document_fingerprint": corpus_fingerprint(train_docs),
        "validation_document_fingerprint": corpus_fingerprint(validation_docs),
        "train_validation_document_id_overlap": len(train_ids & validation_ids),
        "tokenizer_fit_partition": "train_only",
        "tokenizer_sample_seed": seed,
        "tokenizer_sample_target_bytes": sample_bytes,
        "tokenizer_sample_actual_bytes": actual_sample_bytes,
        "tokenizer_sample_sha256": sample_digest,
        "validation_fraction": validation_fraction,
        "sequence_length": seq_len,
        "vocabularies": [],
    }
    for vocab_size in vocab_sizes:
        started = time.perf_counter()
        tokenizer = ByteBPETokenizer.train(samples, vocab_size=vocab_size)
        elapsed = time.perf_counter() - started
        metadata = tokenizer.to_metadata()
        metadata_bytes = json.dumps(
            metadata, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        report["vocabularies"].append({
            "requested_vocab_size": vocab_size,
            "actual_vocab_size": tokenizer.vocab_size,
            "merge_count": len(tokenizer.merges),
            "training_seconds": elapsed,
            "serialized_metadata_bytes": len(metadata_bytes),
            "tokenizer_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            "train_metrics_by_language": _bucket_metrics(train_docs, tokenizer, seq_len),
            "validation_metrics_by_language": _bucket_metrics(validation_docs, tokenizer, seq_len),
        })
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Prepared UTF-8 JSONL corpus with id/text fields")
    parser.add_argument("--output", required=True)
    parser.add_argument("--vocab-sizes", default="1024,2048,4096")
    parser.add_argument("--sample-bytes", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seq-len", type=int, default=256)
    args = parser.parse_args(argv)
    sizes = [int(value) for value in args.vocab_sizes.split(",") if value.strip()]
    if not sizes or any(size < ByteBPETokenizer.BASE_VOCAB_SIZE for size in sizes):
        parser.error("vocab sizes must be >= 260")
    if len(set(sizes)) != len(sizes):
        parser.error("vocab sizes must be unique")
    if args.sample_bytes < 1 or args.seq_len < 2:
        parser.error("sample bytes must be positive and seq-len must be >= 2")
    report = run_diagnostic(
        args.data, args.output, vocab_sizes=sizes, sample_bytes=args.sample_bytes,
        seed=args.seed, validation_fraction=args.validation_fraction, seq_len=args.seq_len,
    )
    for item in report["vocabularies"]:
        zh = item["validation_metrics_by_language"]["zh"]
        en = item["validation_metrics_by_language"]["en"]
        print(
            f"vocab={item['actual_vocab_size']} merges={item['merge_count']} "
            f"seconds={item['training_seconds']:.1f} "
            f"val_zh_tokens_per_char={zh['tokens_per_character']} "
            f"val_en_tokens_per_char={en['tokens_per_character']} "
            f"strict_failures={zh['strict_round_trip_failures'] + en['strict_round_trip_failures']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
