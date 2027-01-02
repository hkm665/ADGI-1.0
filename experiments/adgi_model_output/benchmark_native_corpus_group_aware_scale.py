"""Reproducible synthetic scale benchmark for the opt-in v5 corpus splitter.

This benchmark measures the complete group-aware preparation and independent
source-to-shard replay path. Inputs are synthetic; results must not be presented
as measurements of a private/production corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
try:
    import resource
except ImportError:  # Windows
    resource = None
import sys
import threading
import time

from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards


SCHEMA = "adgi-native-corpus-group-aware-scale-benchmark-v1"


def _rss_high_water_bytes() -> int | None:
    if resource is None:
        return None
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    # Linux/BSD report KiB; macOS reports bytes.
    return int(value if sys.platform == "darwin" else value * 1024)


def _sqlite_bytes(output: Path) -> int:
    total = 0
    for path in output.rglob("adgi-split-*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


class _ResourceSampler:
    def __init__(self, output: Path, interval_seconds: float = 0.005):
        self.output = output
        self.interval_seconds = interval_seconds
        self.peak_sqlite_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.is_set():
            self.peak_sqlite_bytes = max(self.peak_sqlite_bytes, _sqlite_bytes(self.output))
            self._stop.wait(self.interval_seconds)
        self.peak_sqlite_bytes = max(self.peak_sqlite_bytes, _sqlite_bytes(self.output))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()


def generate_synthetic_corpus(
    path: str | Path, *, documents: int, giant_component_fraction: float = 0.0
) -> tuple[str, int, int]:
    if isinstance(documents, bool) or not isinstance(documents, int) or documents < 300:
        raise ValueError("documents must be an integer >= 300")
    if not 0.0 <= giant_component_fraction <= 1.0:
        raise ValueError("giant_component_fraction must be between 0 and 1")
    giant_count = int(documents * giant_component_fraction)
    target = Path(path)
    digest = hashlib.sha256()
    byte_count = 0
    with target.open("wb") as handle:
        for index in range(documents):
            if index < giant_count:
                family = "synthetic-giant-component"
            else:
                family = f"synthetic-pair-{(index - giant_count) // 2:012d}"
            row = {
                "document_id": f"synthetic-document-{index:012d}",
                "text": f"Synthetic natural language record with stable payload {index:012d}",
                "document_family_id": family,
            }
            encoded = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            handle.write(encoded)
            digest.update(encoded)
            byte_count += len(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return digest.hexdigest(), byte_count, giant_count


def run_benchmark(
    output_dir: str | Path,
    *,
    documents: int = 10_000,
    giant_component_fraction: float = 0.0,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source = output / "synthetic_source.jsonl"
    shard_root = output / "shards"
    if shard_root.exists():
        raise FileExistsError(f"benchmark shard directory already exists: {shard_root}")
    source_sha256, source_bytes, giant_count = generate_synthetic_corpus(
        source, documents=documents, giant_component_fraction=giant_component_fraction
    )
    report = {
        "schema": SCHEMA,
        "input_kind": "synthetic_only",
        "documents_requested": documents,
        "source_corpus_sha256": source_sha256,
        "source_corpus_bytes": source_bytes,
        "giant_component_fraction_requested": giant_component_fraction,
        "giant_component_documents_requested": giant_count,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "status": "RUNNING",
    }
    preparation_started = time.perf_counter()
    verification_seconds = None
    manifest = None
    replay = None
    error = None
    with _ResourceSampler(output) as sampler:
        try:
            manifest = prepare_shards(
                source,
                shard_root,
                train_fraction=train_fraction,
                validation_fraction=validation_fraction,
                split_strategy="group_aware",
            )
            preparation_seconds = time.perf_counter() - preparation_started
            verification_started = time.perf_counter()
            replay = verify_source_to_shards(source, shard_root)
            verification_seconds = time.perf_counter() - verification_started
            if not replay.get("valid") or not replay.get("group_aware_verified"):
                raise RuntimeError("independent v5 source-to-shard replay did not verify")
            report["status"] = "VALIDATED"
        except ValueError as exc:
            preparation_seconds = time.perf_counter() - preparation_started
            error = str(exc)
            if "did not populate all partitions" in error:
                report["status"] = "FAILED_CLOSED_EMPTY_PARTITION"
            else:
                raise
    report.update({
        "preparation_seconds": preparation_seconds,
        "verification_seconds": verification_seconds,
        "peak_rss_bytes_process_high_water": _rss_high_water_bytes(),
        "peak_sqlite_file_bytes_sampled": sampler.peak_sqlite_bytes,
        "error": error,
    })
    if manifest is not None:
        split = manifest["split"]
        total = sum(manifest["document_counts"].values())
        report.update({
            "generation_id": manifest["generation_id"],
            "component_count": split["component_count"],
            "largest_component_documents": split["largest_component_documents"],
            "largest_component_fraction": split["largest_component_documents"] / total,
            "document_counts": manifest["document_counts"],
            "partition_document_fractions": {
                name: count / total for name, count in manifest["document_counts"].items()
            },
            "shard_bytes": {
                name: (shard_root / "generations" / manifest["generation_id"] / f"{name}.jsonl").stat().st_size
                for name in ("train", "validation", "test")
            },
            "independent_replay_verified": bool(replay and replay.get("group_aware_verified")),
            "replayed_component_count": replay.get("component_count") if replay else None,
        })
    report_path = output / "benchmark_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--documents", type=int, default=10_000)
    parser.add_argument("--giant-component-fraction", type=float, default=0.0)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--expect-fail-closed", action="store_true")
    args = parser.parse_args(argv)
    result = run_benchmark(
        args.output_dir,
        documents=args.documents,
        giant_component_fraction=args.giant_component_fraction,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    expected = "FAILED_CLOSED_EMPTY_PARTITION" if args.expect_fail_closed else "VALIDATED"
    if result["status"] != expected:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
