#!/usr/bin/env python3
"""Cloud-runner-only synthetic peak-memory probe for BAPL candidate discovery.

Run each scenario in a fresh process so ru_maxrss is attributable to that case.
This does not read OASST1 or fit a tokenizer.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

# Direct script execution places scripts/ rather than the repository root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tracemalloc

from adgi.open_growth_tokenizer import _suffix_automaton_candidates


def make_sequence(scenario: str, size: int) -> list[bytes]:
    if scenario == "repetitive":
        alphabet = [f"repeat-{index}".encode("ascii") for index in range(8)]
        return [alphabet[(index * 5 + index // 11) % len(alphabet)] for index in range(size)]
    if scenario == "high-cardinality":
        return [f"unique-{index:08d}".encode("ascii") for index in range(size)]
    if scenario == "periodic":
        pattern = [b"alpha", b" ", b"beta", b" ", b"gamma", b" "]
        return [pattern[index % len(pattern)] for index in range(size)]
    raise ValueError(f"unknown scenario: {scenario}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("repetitive", "high-cardinality", "periodic"), required=True)
    parser.add_argument("--tokens", type=int, default=6000)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")

    sequence = make_sequence(args.scenario, args.tokens)
    work = 0

    def consume(amount: int = 1) -> None:
        nonlocal work
        work += amount

    tracemalloc.start()
    started = time.perf_counter()
    candidates = _suffix_automaton_candidates([sequence], consume_work=consume)
    elapsed = time.perf_counter() - started
    _, python_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_unit = "KiB" if sys.platform.startswith("linux") else ("bytes" if sys.platform == "darwin" else "platform-dependent")
    rss_bytes = int(rss_raw * 1024) if sys.platform.startswith("linux") else int(rss_raw) if sys.platform == "darwin" else None

    print(json.dumps({
        "schema": "adgi-bapl-synthetic-memory-profile-v1",
        "scenario": args.scenario,
        "input_tokens": len(sequence),
        "input_payload_bytes": sum(map(len, sequence)),
        "candidate_descriptors": len(candidates),
        "deterministic_work_units": work,
        "elapsed_seconds": round(elapsed, 6),
        "tracemalloc_peak_bytes": python_peak,
        "process_peak_rss_raw": rss_raw,
        "process_peak_rss_unit": rss_unit,
        "process_peak_rss_bytes": rss_bytes,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scope": "synthetic candidate discovery only; no OASST1, no tokenizer fitting, no model training",
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
