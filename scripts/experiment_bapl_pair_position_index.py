#!/usr/bin/env python3
"""Research-only exact pair-position index vs KMP for BAPL token-sequence matches.

This experiment does not alter the production miner and does not replace raw-byte
substring search used by exact candidate retokenization.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import tracemalloc
from collections import defaultdict

from adgi.open_growth_tokenizer import _candidate_occurrences


def build_pair_position_index(sequences):
    """Return (pair -> [(doc, position)], build work, indexed position count)."""
    index = defaultdict(list)
    work = 0
    for doc_index, sequence in enumerate(sequences):
        for position in range(len(sequence) - 1):
            index[(sequence[position], sequence[position + 1])].append(
                (doc_index, position)
            )
            work += 1
    return dict(index), work, work


def indexed_occurrences(candidate, sequences, pair_index, consume_work):
    """Exact token-sequence occurrences, anchored on the rarest candidate pair."""
    if len(candidate) < 2:
        return _candidate_occurrences(candidate, sequences, consume_work)
    best_offset = 0
    best_positions = None
    for offset in range(len(candidate) - 1):
        positions = pair_index.get((candidate[offset], candidate[offset + 1]), ())
        consume_work(1)
        if best_positions is None or len(positions) < len(best_positions):
            best_offset = offset
            best_positions = positions
            if not positions:
                return {}
    result = defaultdict(list)
    for doc_index, pair_position in best_positions:
        start = pair_position - best_offset
        sequence = sequences[doc_index]
        consume_work(len(candidate))
        if start < 0 or start + len(candidate) > len(sequence):
            continue
        if sequence[start:start + len(candidate)] == candidate:
            result[doc_index].append(start)
    return dict(result)


def make_scenarios(seed=20270101):
    rng = random.Random(seed)
    pool = [f"t{i:03d}".encode() for i in range(64)]
    repetitive = [[pool[i % 8] for i in range(1024)] for _ in range(8)]
    sparse = []
    for doc in range(512):
        row = [pool[(doc * 7 + j * 11) % len(pool)] for j in range(64)]
        if doc % 64 == 0:
            row[20:24] = [b"rare-A", b"rare-B", b"rare-C", b"rare-D"]
        sparse.append(row)
    random_docs = [
        [rng.choice(pool) for _ in range(rng.randrange(64, 192))]
        for _ in range(128)
    ]
    return {"repetitive": repetitive, "sparse": sparse, "random": random_docs}


def candidate_set(sequences, count=160, seed=1729):
    rng = random.Random(seed)
    candidates = []
    for _ in range(count):
        doc = sequences[rng.randrange(len(sequences))]
        length = rng.randrange(2, min(12, len(doc)) + 1)
        start = rng.randrange(0, len(doc) - length + 1)
        candidates.append(tuple(doc[start:start + length]))
    return candidates


def run_scenario(name, sequences):
    candidates = candidate_set(sequences)
    tracemalloc.start()
    build_start = time.perf_counter()
    pair_index, build_work, indexed_positions = build_pair_position_index(sequences)
    build_seconds = time.perf_counter() - build_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    kmp_work = [0]
    index_work = [build_work]
    kmp_start = time.perf_counter()
    kmp_results = [
        _candidate_occurrences(
            candidate, sequences,
            lambda amount=1: kmp_work.__setitem__(0, kmp_work[0] + amount),
        )
        for candidate in candidates
    ]
    kmp_seconds = time.perf_counter() - kmp_start

    index_start = time.perf_counter()
    index_results = [
        indexed_occurrences(
            candidate, sequences,
            pair_index,
            lambda amount=1: index_work.__setitem__(0, index_work[0] + amount),
        )
        for candidate in candidates
    ]
    index_seconds = time.perf_counter() - index_start

    assert index_results == kmp_results, f"exact occurrence mismatch: {name}"
    total_index_seconds = build_seconds + index_seconds
    return {
        "scenario": name,
        "documents": len(sequences),
        "token_positions": sum(map(len, sequences)),
        "candidate_count": len(candidates),
        "index_pair_positions": indexed_positions,
        "index_build_work": build_work,
        "index_build_seconds": build_seconds,
        "index_query_seconds": index_seconds,
        "index_total_seconds": total_index_seconds,
        "kmp_query_seconds": kmp_seconds,
        "index_peak_tracemalloc_bytes": peak_bytes,
        "kmp_query_work": kmp_work[0],
        "index_build_plus_query_work": index_work[0],
        "exact_occurrence_maps_equal": True,
        "index_faster_including_build": total_index_seconds < kmp_seconds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("all", "repetitive", "sparse", "random"), default="all")
    args = parser.parse_args()
    scenarios = make_scenarios()
    selected = scenarios if args.scenario == "all" else {args.scenario: scenarios[args.scenario]}
    results = [run_scenario(name, sequences) for name, sequences in selected.items()]
    print(json.dumps({
        "schema": "adgi-bapl-pair-position-index-research-v1",
        "synthetic_only": True,
        "production_miner_modified": False,
        "raw_byte_retokenization_search_changed": False,
        "results": results,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
