#!/usr/bin/env python3
"""Profile the complete synthetic BAPL training miner, including repeated scoring rounds.

This is a synthetic-only cloud runner. It never loads OASST1 or trains a model.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer, _fixed_width_token_id_stream_size, _mine_phrases


def make_documents(scenario: str, size: int) -> list[str]:
    if scenario == "sparse-docs":
        if size != 4096:
            raise ValueError("sparse-docs profile requires exactly 4096 lexical items")
        documents = [[f"q{doc:04d}x{item}" for item in range(4)] for doc in range(1024)]
        documents[0] = ["rare", "shared", "rare", "shared"]
        documents[1] = ["rare", "shared", "rare", "shared"]
        return [" ".join(document) for document in documents]
    if scenario == "shared-prefix-adversarial":
        if size != 4096:
            raise ValueError("shared-prefix-adversarial profile requires exactly 4096 lexical items")
        values = [f"shared_{index % 8}" for index in range(size)]
        chunk = size // 4
        return [" ".join(values[start:start + chunk]) for start in range(0, size, chunk)]
    if scenario == "repetitive":
        alphabet = [f"repeat{index}" for index in range(8)]
        values = [alphabet[(index * 5 + index // 11) % len(alphabet)] for index in range(size)]
    elif scenario == "high-cardinality":
        values = [f"unique{index:08d}" for index in range(size)]
    elif scenario == "periodic":
        pattern = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        values = [pattern[index % len(pattern)] for index in range(size)]
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    # Multiple documents exercise document-boundary isolation during full fitting.
    chunk = max(1, size // 4)
    return [" ".join(values[start:start + chunk]) for start in range(0, size, chunk)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("repetitive", "high-cardinality", "periodic", "sparse-docs", "shared-prefix-adversarial"), required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-mining-work", type=int, default=100_000_000)
    args = parser.parse_args()
    if args.tokens < 1 or args.max_new_tokens < 0 or args.max_mining_work < 1:
        parser.error("tokens/work must be positive and max-new-tokens non-negative")

    documents = make_documents(args.scenario, args.tokens)
    tracemalloc.start()
    started = time.perf_counter()
    scoring_stats = {}
    try:
        mined_phrases = _mine_phrases(
            documents,
            max_mining_work=args.max_mining_work,
            max_new_tokens=args.max_new_tokens,
            stats=scoring_stats,
        )
    except ValueError as exc:
        elapsed = time.perf_counter() - started
        _, python_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if args.scenario != "shared-prefix-adversarial" or "max_mining_work" not in str(exc):
            raise
        rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_unit = "KiB" if sys.platform.startswith("linux") else ("bytes" if sys.platform == "darwin" else "platform-dependent")
        rss_bytes = int(rss_raw * 1024) if sys.platform.startswith("linux") else int(rss_raw) if sys.platform == "darwin" else None
        print(json.dumps({
            "schema": "adgi-bapl-full-mining-profile-v1",
            "status": "work_budget_exceeded",
            "scenario": args.scenario,
            "input_documents": len(documents),
            "input_lexical_items": args.tokens,
            "input_payload_bytes": sum(len(document.encode("utf-8")) for document in documents),
            "max_mining_work_budget": args.max_mining_work,
            "elapsed_seconds": round(elapsed, 6),
            "tracemalloc_peak_bytes": python_peak,
            "process_peak_rss_raw": rss_raw,
            "process_peak_rss_unit": rss_unit,
            "process_peak_rss_bytes": rss_bytes,
            **scoring_stats,
            "error": str(exc),
            "scope": "synthetic BAPL resource-gate failure; no OASST1, no model forward/backward, no optimizer, no weight updates",
        }, sort_keys=True))
        return 0
    tokenizer = BoundaryAwarePhraseTokenizer(mined_phrases)
    elapsed = time.perf_counter() - started
    _, python_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metadata_bytes = json.dumps(
        tokenizer.to_metadata(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    raw_byte_tokens = sum(len(document.encode("utf-8")) for document in documents)
    encoded_tokens = sum(len(tokenizer.encode(document, add_bos=False)) for document in documents)
    encoded_stream_bytes = sum(
        _fixed_width_token_id_stream_size(tokenizer.encode(document, add_bos=False))
        for document in documents
    )
    byte_fallback_stream_bytes = sum(
        _fixed_width_token_id_stream_size([byte + 4 for byte in document.encode("utf-8")])
        for document in documents
    )
    baseline_metadata_bytes = len(json.dumps(
        BoundaryAwarePhraseTokenizer().to_metadata(),
        sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8"))
    baseline_total_cost = byte_fallback_stream_bytes + baseline_metadata_bytes
    bapl_total_cost = encoded_stream_bytes + len(metadata_bytes)
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_unit = "KiB" if sys.platform.startswith("linux") else ("bytes" if sys.platform == "darwin" else "platform-dependent")
    rss_bytes = int(rss_raw * 1024) if sys.platform.startswith("linux") else int(rss_raw) if sys.platform == "darwin" else None

    print(json.dumps({
        "schema": "adgi-bapl-full-mining-profile-v1",
        "status": "completed",
        "scenario": args.scenario,
        "input_documents": len(documents),
        "input_lexical_items": args.tokens,
        "input_payload_bytes": raw_byte_tokens,
        "max_new_tokens": args.max_new_tokens,
        "max_mining_work_budget": args.max_mining_work,
        **scoring_stats,
        "mined_phrase_count": len(tokenizer.phrases),
        "phrase_dictionary_payload_bytes": sum(map(len, tokenizer.phrases)),
        "serialized_metadata_bytes": len(metadata_bytes),
        "byte_fallback_token_count": raw_byte_tokens,
        "bapl_encoded_token_count": encoded_tokens,
        "bapl_token_stream_bytes": encoded_stream_bytes,
        "byte_fallback_token_stream_bytes": byte_fallback_stream_bytes,
        "baseline_metadata_bytes": baseline_metadata_bytes,
        "baseline_total_cost_bytes": baseline_total_cost,
        "bapl_total_cost_bytes": bapl_total_cost,
        "total_cost_reduction_bytes": baseline_total_cost - bapl_total_cost,
        "token_count_reduction": raw_byte_tokens - encoded_tokens,
        "elapsed_seconds": round(elapsed, 6),
        "tracemalloc_peak_bytes": python_peak,
        "process_peak_rss_raw": rss_raw,
        "process_peak_rss_unit": rss_unit,
        "process_peak_rss_bytes": rss_bytes,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scope": "synthetic full BAPL train/mining only; no OASST1, no model forward/backward, no optimizer, no weight updates",
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
