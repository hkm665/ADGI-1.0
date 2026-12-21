"""Matched-input v5/v6 benchmark for group-aware corpus splitting.

One immutable JSONL corpus is generated once and reused byte-for-byte by both
strategies. Each measurement runs in a fresh child process to isolate RSS
high-water marks and avoid cross-strategy process-state contamination.
Synthetic-only: this is an algorithm comparison, not a production-corpus claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import (
    generate_synthetic_corpus,
)


SCHEMA = "adgi-matched-v5-v6-corpus-benchmark-v1"
STRATEGIES = {
    "v5": "group_aware",
    "v6": "group_aware_residual",
}


def _worker(source: Path, output: Path, strategy: str) -> dict:
    import resource
    from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
    from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards

    output.mkdir(parents=True, exist_ok=False)
    shard_root = output / "shards"
    started = time.perf_counter()
    cpu_started = time.process_time()
    manifest = prepare_shards(source, shard_root, split_strategy=strategy)
    preparation_seconds = time.perf_counter() - started
    preparation_cpu_seconds = time.process_time() - cpu_started

    verify_started = time.perf_counter()
    verify_cpu_started = time.process_time()
    replay = verify_source_to_shards(source, shard_root)
    verification_seconds = time.perf_counter() - verify_started
    verification_cpu_seconds = time.process_time() - verify_cpu_started
    if not replay.get("valid") or not replay.get("group_aware_verified"):
        raise RuntimeError(f"{strategy} independent replay failed")
    if strategy == "group_aware_residual" and not replay.get("residual_allocation_verified"):
        raise RuntimeError("v6 residual allocation replay failed")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
    split = manifest["split"]
    result = {
        "strategy": strategy,
        "preparation_seconds": preparation_seconds,
        "preparation_cpu_seconds": preparation_cpu_seconds,
        "verification_seconds": verification_seconds,
        "verification_cpu_seconds": verification_cpu_seconds,
        "process_peak_rss_bytes": rss_bytes,
        "document_counts": manifest["document_counts"],
        "component_count": split["component_count"],
        "largest_component_documents": split["largest_component_documents"],
        "independent_replay_verified": True,
    }
    if strategy == "group_aware_residual":
        allocation = split["residual_allocation"]
        result.update({
            "phase_seconds": allocation.get("phase_seconds", {}),
            "refinement_candidate_evaluations": allocation.get("refinement_candidate_evaluations", 0),
            "pairwise_candidate_evaluations": allocation.get("pairwise_candidate_evaluations", 0),
            "refinement_passes": allocation.get("refinement_passes", 0),
            "refinement_moves": allocation.get("refinement_moves", 0),
            "pairwise_refinement_passes": allocation.get("pairwise_refinement_passes", 0),
            "pairwise_refinement_moves": allocation.get("pairwise_refinement_moves", 0),
            "document_targets": allocation["document_targets"],
            "document_actual": allocation["document_actual"],
            "document_max_abs_residual_fraction": allocation["document_max_abs_residual_fraction"],
            "byte_targets": allocation["byte_targets"],
            "byte_actual": allocation["byte_actual"],
            "byte_max_abs_residual_fraction": allocation["byte_max_abs_residual_fraction"],
        })
    return result


def _median(rows: list[dict], key: str):
    values = [row[key] for row in rows if row.get(key) is not None]
    return statistics.median(values) if values else None


def run(output_dir: Path, *, documents: int, giant_fraction: float, repeats: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    source = output_dir / "matched_source.jsonl"
    source_sha, source_bytes, giant_count = generate_synthetic_corpus(
        source, documents=documents, giant_component_fraction=giant_fraction
    )
    # Verify the on-disk input independently before timing either implementation.
    source_hasher = hashlib.sha256()
    with source.open("rb") as source_stream:
        for chunk in iter(lambda: source_stream.read(1024 * 1024), b""):
            source_hasher.update(chunk)
    actual_sha = source_hasher.hexdigest()
    if actual_sha != source_sha or source.stat().st_size != source_bytes:
        raise RuntimeError("generated source fingerprint/byte count mismatch")

    measurements = {"v5": [], "v6": []}
    order = [("v5", "v6") if i % 2 == 0 else ("v6", "v5") for i in range(repeats)]
    for repeat, pair in enumerate(order, start=1):
        for label in pair:
            worker_dir = output_dir / f"repeat-{repeat}-{label}"
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--source", str(source),
                "--worker-output", str(worker_dir),
                "--strategy", STRATEGIES[label],
            ]
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True,
                env={**os.environ, "PYTHONHASHSEED": "0"},
            )
            row = json.loads(completed.stdout)
            row["repeat"] = repeat
            measurements[label].append(row)

    summaries = {}
    for label, rows in measurements.items():
        summaries[label] = {
            key: _median(rows, key)
            for key in (
                "preparation_seconds", "preparation_cpu_seconds",
                "verification_seconds", "verification_cpu_seconds",
                "process_peak_rss_bytes",
            )
        }
        summaries[label]["runs"] = len(rows)

    # Guard against accidental input drift: both strategies share this exact digest.
    report = {
        "schema": SCHEMA,
        "input_kind": "synthetic_only",
        "documents": documents,
        "giant_component_fraction": giant_fraction,
        "giant_component_documents": giant_count,
        "source_corpus_sha256": source_sha,
        "source_corpus_bytes": source_bytes,
        "source_hash_method": "streaming_sha256_1MiB",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repeats": repeats,
        "alternating_execution_order": True,
        "strategies": summaries,
        "measurements": measurements,
        "same_input_verified": True,
        "all_independent_replays_verified": all(
            row["independent_replay_verified"]
            for rows in measurements.values() for row in rows
        ),
    }
    report["timing_ratios_v6_over_v5"] = {
        key: (
            summaries["v6"][key] / summaries["v5"][key]
            if summaries["v5"][key] else None
        )
        for key in (
            "preparation_seconds", "preparation_cpu_seconds",
            "verification_seconds", "verification_cpu_seconds",
        )
    }
    target = output_dir / "matched_benchmark_report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir")
    parser.add_argument("--documents", type=int, default=10_000)
    parser.add_argument("--giant-component-fraction", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--worker-output")
    parser.add_argument("--strategy", choices=tuple(STRATEGIES.values()))
    args = parser.parse_args(argv)
    if args.worker:
        result = _worker(Path(args.source), Path(args.worker_output), args.strategy)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if not args.output_dir or args.documents < 300 or args.repeats < 1:
        parser.error("--output-dir is required; documents must be >=300 and repeats >=1")
    report = run(
        Path(args.output_dir), documents=args.documents,
        giant_fraction=args.giant_component_fraction, repeats=args.repeats,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_independent_replays_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
