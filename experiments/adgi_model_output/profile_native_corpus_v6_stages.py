"""Single-run stage profile for the v6 residual-aware corpus preparation path.

Synthetic-only diagnostic. It does not alter allocator behavior or choose a
new algorithm; it records wall/CPU time for the major preparation stages and
allocator subphases, then independently verifies the produced shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import (
    generate_synthetic_corpus,
)
from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=100_000)
    parser.add_argument("--giant-component-fraction", type=float, default=0.05)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "profile_source.jsonl"
    source_sha, source_bytes, giant_count = generate_synthetic_corpus(
        source, documents=args.documents,
        giant_component_fraction=args.giant_component_fraction,
    )
    source_hasher = hashlib.sha256()
    with source.open("rb") as source_handle:
        for block in iter(lambda: source_handle.read(1024 * 1024), b""):
            source_hasher.update(block)
    if source_hasher.hexdigest() != source_sha:
        raise RuntimeError("generated source SHA-256 mismatch")

    started = time.perf_counter()
    cpu_started = time.process_time()
    manifest = prepare_shards(
        source, output / "prepared",
        split_strategy="group_aware_residual",
        residual_digest_strategy="batched",
    )
    preparation_wall = time.perf_counter() - started
    preparation_cpu = time.process_time() - cpu_started

    verify_started = time.perf_counter()
    verify_cpu_started = time.process_time()
    replay = verify_source_to_shards(source, output / "prepared")
    verification_wall = time.perf_counter() - verify_started
    verification_cpu = time.process_time() - verify_cpu_started
    if not replay.get("valid") or not replay.get("group_aware_verified") or not replay.get("residual_allocation_verified"):
        raise RuntimeError("independent shard replay failed")

    report = {
        "schema": "adgi-v6-stage-profile-v1",
        "input_kind": "synthetic_only",
        "documents": args.documents,
        "giant_component_fraction": args.giant_component_fraction,
        "giant_component_documents": giant_count,
        "source_corpus_sha256": source_sha,
        "source_corpus_bytes": source_bytes,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "preparation_wall_seconds": preparation_wall,
        "preparation_cpu_seconds": preparation_cpu,
        "verification_wall_seconds": verification_wall,
        "verification_cpu_seconds": verification_cpu,
        "runtime_diagnostics": manifest.get("runtime_diagnostics"),
        "document_counts": manifest.get("document_counts"),
        "component_count": manifest["split"].get("component_count"),
        "largest_component_documents": manifest["split"].get("largest_component_documents"),
        "independent_replay_verified": True,
    }
    (output / "v6_stage_profile_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
