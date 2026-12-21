"""Isolate the ASCII NFC-boundary predicate cost on corpus-derived scalars.

This microbenchmark intentionally excludes SQLite, shard writing, provenance,
and replay. It compares only the old and optimized boundary predicates over
the exact same deterministic sample of (pending segment, next scalar) pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import time
import unicodedata

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import generate_synthetic_corpus


def legacy_safe_boundary(segment: tuple[str, ...], char: str) -> bool:
    if not segment:
        return False
    if unicodedata.combining(char) != 0:
        return False
    pending = "".join(segment)
    normalized_char = unicodedata.normalize("NFC", char)
    if not normalized_char or unicodedata.combining(normalized_char[0]) != 0:
        return False
    return unicodedata.normalize("NFC", pending + char) == unicodedata.normalize("NFC", pending) + normalized_char


def optimized_safe_boundary(segment: tuple[str, ...], char: str) -> bool:
    if not segment:
        return False
    if char.isascii():
        return True
    if unicodedata.combining(char) != 0:
        return False
    pending = "".join(segment)
    normalized_char = unicodedata.normalize("NFC", char)
    if not normalized_char or unicodedata.combining(normalized_char[0]) != 0:
        return False
    return unicodedata.normalize("NFC", pending + char) == unicodedata.normalize("NFC", pending) + normalized_char


def _sample_pairs(source: Path, limit: int, seed: int, scan_limit: int) -> tuple[dict[str, list[tuple[tuple[str, ...], str]]], dict[str, int], int]:
    rng = random.Random(seed)
    samples = {"ascii": [], "non_ascii": []}
    seen = {"ascii": 0, "non_ascii": 0}
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str):
                raise ValueError("every JSONL row must contain string text")
            segment: list[str] = []
            for char in text:
                category = "ascii" if char.isascii() else "non_ascii"
                seen[category] += 1
                pair = (tuple(segment), char)
                bucket = samples[category]
                if len(bucket) < limit:
                    bucket.append(pair)
                else:
                    slot = rng.randrange(seen[category])
                    if slot < limit:
                        bucket[slot] = pair
                if legacy_safe_boundary(tuple(segment), char):
                    segment.clear()
                segment.append(char)
    return samples


def _timed(predicate, pairs):
    started = time.perf_counter()
    checksum = 0
    for segment, char in pairs:
        checksum += bool(predicate(segment, char))
    return time.perf_counter() - started, checksum


def _measure_category(pairs, repeats: int) -> dict:
    if not pairs:
        return {"status": "NO_SAMPLES", "samples": 0}
    for segment, char in pairs[: min(1000, len(pairs))]:
        if legacy_safe_boundary(segment, char) != optimized_safe_boundary(segment, char):
            raise RuntimeError("baseline and optimized predicates disagree")
    timings = {"baseline": [], "optimized": []}
    checksums = {"baseline": [], "optimized": []}
    # Alternate order after one untimed warmup to reduce dispatch/order bias.
    for predicate in (legacy_safe_boundary, optimized_safe_boundary):
        _timed(predicate, pairs[: min(1000, len(pairs))])
    for index in range(repeats):
        order = ("baseline", "optimized") if index % 2 == 0 else ("optimized", "baseline")
        for mode in order:
            predicate = legacy_safe_boundary if mode == "baseline" else optimized_safe_boundary
            elapsed, checksum = _timed(predicate, pairs)
            timings[mode].append(elapsed)
            checksums[mode].append(checksum)
    if checksums["baseline"] != checksums["optimized"]:
        raise RuntimeError("baseline and optimized decision checksums differ")
    base_median = statistics.median(timings["baseline"])
    opt_median = statistics.median(timings["optimized"])
    return {
        "status": "VALIDATED",
        "samples": len(pairs),
        "baseline_median_seconds": base_median,
        "optimized_median_seconds": opt_median,
        "optimized_over_baseline": opt_median / base_median,
        "paired_ratios": [o / b for b, o in zip(timings["baseline"], timings["optimized"])],
        "decision_checksum": checksums["baseline"][0],
    }


def run(source: Path, *, sample_limit: int = 200_000, repeats: int = 7, seed: int = 20261221, scan_limit: int = 1_000_000) -> dict:
    if repeats < 5:
        raise ValueError("use at least five repeats")
    if sample_limit < 100:
        raise ValueError("sample_limit must be at least 100")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    samples, seen, scanned = _sample_pairs(source, sample_limit, seed, scan_limit)
    return {
        "schema": "adgi-streaming-normalization-boundary-microbenchmark-v1",
        "input_sha256": digest,
        "input_bytes": source.stat().st_size,
        "input_kind": "synthetic_or_external_jsonl",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "unicodedata_version": unicodedata.unidata_version,
        "sample_limit_per_category": sample_limit,\n        "scan_limit": scan_limit,\n        "scanned_scalars": scanned,\n        "candidate_scalars_seen": seen,
        "repeats": repeats,
        "seed": seed,
        "ascii_candidates": _measure_category(samples["ascii"], repeats),
        "non_ascii_candidates": _measure_category(samples["non_ascii"], repeats),
        "scope": "predicate_only; excludes SQLite, shard writing, provenance, and replay",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--corpus", type=Path)
    group.add_argument("--documents", type=int, default=100_000)
    parser.add_argument("--sample-limit", type=int, default=200_000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.corpus is None:
        source = args.output.with_name("boundary-microbenchmark-source.jsonl")
        source.parent.mkdir(parents=True, exist_ok=True)
        generate_synthetic_corpus(source, documents=args.documents)
    else:
        source = args.corpus.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.resolve() == args.output.resolve():
            raise ValueError("output must not overwrite the source corpus")
    report = run(source, sample_limit=args.sample_limit, repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
