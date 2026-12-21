"""Strict same-input v6 digest implementation ablation.

Compares the legacy per-component digest queries with the batched ordered
SQLite scan while holding the v6 allocator, corpus, runner, and verifier fixed.
Synthetic-only. Every measurement runs in a fresh child process.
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

SCHEMA = "adgi-v6-digest-ablation-v1"
MODES = ("legacy_per_component", "batched")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _worker(source: Path, output: Path, mode: str) -> dict:
    import resource
    from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
    from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards

    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cpu_started = time.process_time()
    manifest = prepare_shards(
        source, output / "prepared",
        split_strategy="group_aware_residual",
        residual_digest_strategy=mode,
    )
    preparation_seconds = time.perf_counter() - started
    preparation_cpu_seconds = time.process_time() - cpu_started

    verify_started = time.perf_counter()
    verify_cpu_started = time.process_time()
    replay = verify_source_to_shards(source, output / "prepared")
    verification_seconds = time.perf_counter() - verify_started
    verification_cpu_seconds = time.process_time() - verify_cpu_started
    if not replay.get("valid") or not replay.get("group_aware_verified"):
        raise RuntimeError(f"{mode} independent replay failed")
    if not replay.get("residual_allocation_verified"):
        raise RuntimeError(f"{mode} residual allocation replay failed")

    allocation = manifest["split"]["residual_allocation"]
    generation = output / "prepared" / "generations" / manifest["generation_id"]
    shard_hashes = {
        name: _sha256_file(generation / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
    return {
        "mode": mode,
        "preparation_seconds": preparation_seconds,
        "preparation_cpu_seconds": preparation_cpu_seconds,
        "verification_seconds": verification_seconds,
        "verification_cpu_seconds": verification_cpu_seconds,
        "process_peak_rss_bytes": rss_bytes,
        "component_digest_phase_seconds": allocation["component_digest_phase_seconds"],
        "component_digest_phase_cpu_seconds": allocation["component_digest_phase_cpu_seconds"],
        "document_counts": manifest["document_counts"],
        "component_count": allocation["component_count"],
        "largest_component_documents": allocation["largest_component_documents"],
        "document_max_abs_residual_fraction": allocation["document_max_abs_residual_fraction"],
        "byte_max_abs_residual_fraction": allocation["byte_max_abs_residual_fraction"],
        "output_shard_sha256": shard_hashes,
        "independent_replay_verified": True,
    }


def _median(rows: list[dict], key: str):
    return statistics.median(row[key] for row in rows)


def run(output_dir: Path, *, documents: int, giant_fraction: float, repeats: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    source = output_dir / "matched_source.jsonl"
    source_sha, source_bytes, giant_count = generate_synthetic_corpus(
        source, documents=documents, giant_component_fraction=giant_fraction
    )
    actual_sha = _sha256_file(source)
    if actual_sha != source_sha or source.stat().st_size != source_bytes:
        raise RuntimeError("generated source fingerprint/byte count mismatch")

    measurements = {mode: [] for mode in MODES}
    order = [
        MODES if index % 2 == 0 else tuple(reversed(MODES))
        for index in range(repeats)
    ]
    for repeat, pair in enumerate(order, start=1):
        for mode in pair:
            worker_dir = output_dir / f"repeat-{repeat}-{mode}"
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--source", str(source),
                "--worker-output", str(worker_dir), "--mode", mode,
            ]
            completed = subprocess.run(
                command, check=False, capture_output=True, text=True,
                env={**os.environ, "PYTHONHASHSEED": "0"},
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{mode} worker failed (exit={completed.returncode}): "
                    f"{completed.stderr[-12000:]}"
                )
            row = json.loads(completed.stdout)
            row["repeat"] = repeat
            measurements[mode].append(row)

    summaries = {}
    metric_keys = (
        "preparation_seconds", "preparation_cpu_seconds",
        "verification_seconds", "verification_cpu_seconds",
        "process_peak_rss_bytes", "component_digest_phase_seconds",
        "component_digest_phase_cpu_seconds",
    )
    for mode, rows in measurements.items():
        summaries[mode] = {key: _median(rows, key) for key in metric_keys}
        summaries[mode]["runs"] = len(rows)

    output_equivalence = all(
        measurements["legacy_per_component"][index]["output_shard_sha256"]
        == measurements["batched"][index]["output_shard_sha256"]
        for index in range(repeats)
    )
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
        "modes": summaries,
        "measurements": measurements,
        "same_input_verified": True,
        "output_equivalence_verified": output_equivalence,
        "all_independent_replays_verified": all(
            row["independent_replay_verified"]
            for rows in measurements.values() for row in rows
        ),
    }
    report["batched_over_legacy_ratios"] = {
        key: summaries["batched"][key] / summaries["legacy_per_component"][key]
        for key in metric_keys
        if summaries["legacy_per_component"][key]
    }
    (output_dir / "v6_digest_ablation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir")
    parser.add_argument("--documents", type=int, default=100_000)
    parser.add_argument("--giant-component-fraction", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--worker-output")
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args(argv)
    if args.worker:
        result = _worker(Path(args.source), Path(args.worker_output), args.mode)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if not args.output_dir or args.documents < 300 or args.repeats < 1:
        parser.error("--output-dir is required; documents must be >=300 and repeats >=1")
    report = run(
        Path(args.output_dir), documents=args.documents,
        giant_fraction=args.giant_component_fraction, repeats=args.repeats,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_independent_replays_verified"] and report["output_equivalence_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
