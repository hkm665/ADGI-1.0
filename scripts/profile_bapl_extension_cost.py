#!/usr/bin/env python3
"""Synthetic-only cloud profile for BAPL extension scoring and lineage costs."""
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

from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer, _serialized_corpus_cost


def profile(scenario: str) -> dict:
    if scenario == "lineage-overhead-blocks-growth":
        base = BoundaryAwarePhraseTokenizer()
        documents = ["abc abc abc abc"]
        candidate_child = BoundaryAwarePhraseTokenizer(
            [b"abc abc"],
            parent_fingerprint=base.fingerprint,
            lineage_fingerprints=(base.fingerprint,),
        )
        baseline_cost = _serialized_corpus_cost(
            documents, base, consume_work=lambda amount=1: None
        )
        candidate_cost = _serialized_corpus_cost(
            documents, candidate_child, consume_work=lambda amount=1: None
        )
        tracemalloc.start()
        started = time.perf_counter()
        extended = base.extend(
            documents, max_new_tokens=1, max_mining_work=5_000_000
        )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert extended is base
        assert candidate_cost > baseline_cost
        candidate_child_cost = candidate_cost
        final_cost = baseline_cost
        phrase_count = 0
        lineage_length = len(base.lineage_fingerprints)
    elif scenario == "parent-dictionary-growth":
        root = BoundaryAwarePhraseTokenizer([b"root phrase"])
        base = BoundaryAwarePhraseTokenizer(
            [b"alpha beta"],
            parent_fingerprint=root.fingerprint,
            lineage_fingerprints=(root.fingerprint,),
        )
        documents = ["alpha beta gamma alpha beta gamma"] * 3
        baseline_cost = _serialized_corpus_cost(
            documents, base, consume_work=lambda amount=1: None
        )
        tracemalloc.start()
        started = time.perf_counter()
        extended = base.extend(
            documents, max_new_tokens=1, max_mining_work=5_000_000
        )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert extended is not base
        final_cost = _serialized_corpus_cost(
            documents, extended, consume_work=lambda amount=1: None
        )
        assert final_cost < baseline_cost
        candidate_child_cost = final_cost
        phrase_count = len(extended.phrases) - len(base.phrases)
        lineage_length = len(extended.lineage_fingerprints)
    else:
        raise ValueError(scenario)

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = int(rss_raw * 1024) if sys.platform.startswith("linux") else int(rss_raw)
    return {
        "schema": "adgi-bapl-extension-cost-profile-v1",
        "scenario": scenario,
        "document_count": len(documents),
        "input_bytes": sum(len(item.encode("utf-8")) for item in documents),
        "parent_phrase_count": len(base.phrases),
        "new_phrase_count": phrase_count,
        "parent_lineage_length": len(base.lineage_fingerprints),
        "result_lineage_length": lineage_length,
        "baseline_parent_total_bytes": baseline_cost,
        "candidate_child_total_bytes": candidate_child_cost,
        "result_total_bytes": final_cost,
        "total_cost_reduction_bytes": baseline_cost - final_cost,
        "result_is_parent": extended is base,
        "elapsed_seconds": round(elapsed, 6),
        "tracemalloc_peak_bytes": peak,
        "process_peak_rss_bytes": rss_bytes,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scope": "synthetic extension-only accounting; no OASST1, no model training, no sampler or weight updates",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("lineage-overhead-blocks-growth", "parent-dictionary-growth"), required=True)
    args = parser.parse_args()
    print(json.dumps(profile(args.scenario), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
