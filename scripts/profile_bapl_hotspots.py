#!/usr/bin/env python3
"""Profile BAPL candidate-scoring hotspots on deterministic synthetic corpora.

This runner is diagnostic only: it does not load OASST1 or train/update a model.
"""
from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adgi.open_growth_tokenizer import _mine_phrases
from profile_bapl_full_mining import make_documents
from compare_bapl_byte_bpe_matched_vocab import _documents as make_comparison_documents


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("repetitive", "periodic", "mixed-multilingual", "independent-mixed"), required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-phrase-units", type=int, default=None)
    parser.add_argument("--max-mining-work", type=int, default=100_000_000)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    if args.tokens < 1 or args.max_new_tokens < 0 or args.max_mining_work < 1 or args.top < 1:
        parser.error("tokens/work/top must be positive and max-new-tokens non-negative")

    documents = (
        make_documents(args.scenario, args.tokens)
        if args.scenario in ("repetitive", "periodic")
        else make_comparison_documents(args.scenario, args.tokens, False, 0)
    )
    mining_stats = {}
    profiler = cProfile.Profile()
    started = time.perf_counter()
    profiler.enable()
    phrases = _mine_phrases(
        documents,
        max_mining_work=args.max_mining_work,
        max_new_tokens=args.max_new_tokens,
        max_phrase_units=args.max_phrase_units,
        stats=mining_stats,
    )
    profiler.disable()
    elapsed = time.perf_counter() - started

    entries = []
    for (filename, line, function), (primitive_calls, calls, self_time, cumulative_time, _) in pstats.Stats(profiler).stats.items():
        entries.append({
            "file": Path(filename).name,
            "line": line,
            "function": function,
            "primitive_calls": primitive_calls,
            "calls": calls,
            "self_seconds": round(self_time, 6),
            "cumulative_seconds": round(cumulative_time, 6),
        })
    entries.sort(key=lambda item: (-item["cumulative_seconds"], -item["self_seconds"], item["file"], item["line"]))
    result = {
        "schema": "adgi-bapl-cprofile-hotspots-v1",
        "scenario": args.scenario,
        "max_phrase_units": args.max_phrase_units,
        "input_documents": len(documents),
        "input_lexical_items": args.tokens,
        "mined_phrase_count": len(phrases),
        "wall_elapsed_seconds": round(elapsed, 6),
        "profiled_function_count": len(entries),
        "top_functions": entries[:args.top],
        "mining_stats": mining_stats,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "scope": "synthetic BAPL candidate-scoring profile only; no OASST1, no model forward/backward, no optimizer, no weight updates",
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
