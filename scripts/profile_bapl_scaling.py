#!/usr/bin/env python3
"""Synthetic sparse-document and adversarial scaling profile for BAPL mining."""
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

from adgi.open_growth_tokenizer import (
    BoundaryAwarePhraseTokenizer,
    _lexical_spans,
    _mine_phrases,
    _serialized_corpus_cost,
)


def make_documents(
    scenario: str, documents: int, items_per_document: int
) -> tuple[list[str], int]:
    if documents < 1 or items_per_document < 1:
        raise ValueError("documents and items_per_document must be positive")

    if scenario == "sparse-repetitive":
        repeated_documents = max(2, documents // 64)
        result = []
        for index in range(documents):
            if index < repeated_documents:
                tokens = ["rareanchor", "phrase", "sharedtail"]
                tokens.extend(
                    f"repeatdoc{index}slot{slot}"
                    for slot in range(items_per_document - len(tokens))
                )
            else:
                tokens = [
                    f"unique{index:08d}slot{slot:03d}"
                    for slot in range(items_per_document)
                ]
            result.append(" ".join(tokens))
        return result, repeated_documents

    if scenario == "sparse-unique":
        result = [
            " ".join(
                f"unique{index:08d}slot{slot:03d}"
                for slot in range(items_per_document)
            )
            for index in range(documents)
        ]
        return result, 0

    if scenario == "overlap-adversarial":
        # A long single-document periodic sequence creates many repeated
        # overlapping substrings and stresses all-length SAM candidate output.
        return [" ".join(["alpha"] * items_per_document)], 1

    if scenario == "nested-prefix-adversarial":
        # Distinct lexical spans share a long byte prefix but never repeat.
        prefix = "a" * 256
        result = [
            f"{prefix}{index:08d}" for index in range(documents)
        ]
        return result, 0

    raise ValueError(f"unknown scenario: {scenario}")


def run_case(
    scenario: str,
    documents: int,
    items_per_document: int,
    max_new_tokens: int,
    max_mining_work: int,
) -> dict:
    corpus, repeated_documents = make_documents(
        scenario, documents, items_per_document
    )
    lexical_items = sum(len(_lexical_spans(text)) for text in corpus)
    input_bytes = sum(len(text.encode("utf-8")) for text in corpus)
    stats: dict[str, int] = {"work_units_consumed": 0}

    tracemalloc.start()
    started = time.perf_counter()
    status = "completed"
    error = None
    phrases: tuple[bytes, ...] = ()
    try:
        phrases = _mine_phrases(
            corpus,
            max_mining_work=max_mining_work,
            max_new_tokens=max_new_tokens,
            stats=stats,
        )
    except ValueError as exc:
        if "exceeded max_mining_work" not in str(exc):
            raise
        status = "budget_exhausted"
        error = str(exc)
    elapsed = time.perf_counter() - started
    _, python_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_unit = (
        "KiB" if sys.platform.startswith("linux")
        else ("bytes" if sys.platform == "darwin" else "platform-dependent")
    )
    rss_bytes = (
        int(rss_raw * 1024) if sys.platform.startswith("linux")
        else (int(rss_raw) if sys.platform == "darwin" else None)
    )

    baseline_cost = None
    result_cost = None
    metadata_bytes = None
    phrase_count = None
    if status == "completed":
        tokenizer = BoundaryAwarePhraseTokenizer(phrases)
        baseline = BoundaryAwarePhraseTokenizer()
        baseline_cost = _serialized_corpus_cost(
            corpus, baseline, consume_work=lambda amount=1: None
        )
        result_cost = _serialized_corpus_cost(
            corpus, tokenizer, consume_work=lambda amount=1: None
        )
        metadata_bytes = len(
            json.dumps(
                tokenizer.to_metadata(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        )
        phrase_count = len(phrases)
        if result_cost > baseline_cost:
            raise AssertionError("greedy miner increased exact serialized cost")

    return {
        "schema": "adgi-bapl-scaling-profile-v1",
        "scenario": scenario,
        "document_count": len(corpus),
        "repeated_document_count": repeated_documents,
        "items_per_document_requested": items_per_document,
        "input_lexical_items": lexical_items,
        "input_utf8_bytes": input_bytes,
        "max_new_tokens": max_new_tokens,
        "max_mining_work": max_mining_work,
        "work_units_consumed": stats.get("work_units_consumed", 0),
        "status": status,
        "error": error,
        "phrase_count": phrase_count,
        "baseline_total_cost_bytes": baseline_cost,
        "result_total_cost_bytes": result_cost,
        "total_cost_reduction_bytes": (
            baseline_cost - result_cost
            if baseline_cost is not None and result_cost is not None
            else None
        ),
        "serialized_metadata_bytes": metadata_bytes,
        "elapsed_seconds": round(elapsed, 6),
        "tracemalloc_peak_bytes": python_peak,
        "process_peak_rss_raw": rss_raw,
        "process_peak_rss_unit": rss_unit,
        "process_peak_rss_bytes": rss_bytes,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scope": (
            "synthetic sparse-document/adversarial tokenizer mining only; "
            "no OASST1, no model training, no optimizer, no weight updates"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=(
            "sparse-repetitive",
            "sparse-unique",
            "overlap-adversarial",
            "nested-prefix-adversarial",
        ),
        required=True,
    )
    parser.add_argument("--documents", type=int, default=128)
    parser.add_argument("--items-per-document", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-mining-work", type=int, default=5_000_000)
    args = parser.parse_args()
    if (
        args.documents < 1
        or args.items_per_document < 1
        or args.max_new_tokens < 0
        or args.max_mining_work < 1
    ):
        parser.error("sizes/work must be positive and max-new-tokens non-negative")
    print(
        json.dumps(
            run_case(
                args.scenario,
                args.documents,
                args.items_per_document,
                args.max_new_tokens,
                args.max_mining_work,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
