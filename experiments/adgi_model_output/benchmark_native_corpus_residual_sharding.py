"""Synthetic scale benchmark for the integrated SQLite residual-aware v5 splitter.

This exercises the real prepare_shards(..., split_strategy="group_aware_residual")
path and the independent source-to-shard replay. Inputs are synthetic only.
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
except ImportError:  # pragma: no cover - Windows
    resource = None
import sys
import threading
import time

from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards


SCHEMA = "adgi-native-corpus-residual-sharding-scale-v1"
ALGORITHM = "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement"


def _rss_high_water_bytes() -> int | None:
    if resource is None:
        return None
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    return int(value if sys.platform == "darwin" else value * 1024)


def _sqlite_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("adgi-split-*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


class _ResourceSampler:
    def __init__(self, root: Path, interval_seconds: float = 0.01, *, enabled: bool = True):
        if interval_seconds <= 0:
            raise ValueError("sampler interval must be positive")
        self.root = root
        self.interval_seconds = interval_seconds
        self.enabled = enabled
        self.peak_sqlite_bytes = 0
        self.sample_count = 0
        self.scan_seconds = 0.0
        self.final_sqlite_bytes = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _record_sample(self, *, update_peak: bool = True):
        started = time.perf_counter()
        size = _sqlite_bytes(self.root)
        self.scan_seconds += time.perf_counter() - started
        self.sample_count += 1
        self.final_sqlite_bytes = size
        if update_peak:
            self.peak_sqlite_bytes = max(self.peak_sqlite_bytes, size)

    def _sample(self):
        while not self._stop.is_set():
            self._record_sample()
            self._stop.wait(self.interval_seconds)

    def __enter__(self):
        if self.enabled:
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            self._stop.set()
            self._thread.join()
        # The benchmark has already cleaned up its temporary SQLite database.
        # Record this final observation separately; it is NOT a peak measurement.
        if not self.enabled:
            self._record_sample(update_peak=False)


def generate_synthetic_corpus(
    path: str | Path, *, documents: int, giant_component_fraction: float = 0.0
) -> tuple[str, int, int]:
    if isinstance(documents, bool) or not isinstance(documents, int) or documents < 300:
        raise ValueError("documents must be an integer >= 300")
    if (isinstance(giant_component_fraction, bool)
            or not isinstance(giant_component_fraction, (int, float))
            or not 0.0 <= giant_component_fraction <= 1.0):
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
            # Vary raw JSONL byte lengths so the byte objective is exercised
            # against measured record sizes rather than a document-count proxy.
            payload = "x" * (16 + ((index * 37) % 2048))
            row = {
                "document_id": f"synthetic-document-{index:012d}",
                "text": f"Synthetic natural language record {index:012d} {payload}",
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
    byte_balance_weight: float = 0.5,
    resource_sampler_enabled: bool = True,
    sampler_interval_seconds: float = 0.01,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source = output / "synthetic_source.jsonl"
    shard_root = output / "residual-shards"
    if shard_root.exists():
        raise FileExistsError(f"benchmark shard directory already exists: {shard_root}")
    source_sha256, source_bytes, giant_count = generate_synthetic_corpus(
        source, documents=documents, giant_component_fraction=giant_component_fraction
    )
    report = {
        "schema": SCHEMA,
        "input_kind": "synthetic_only",
        "strategy": "group_aware_residual",
        "algorithm": ALGORITHM,
        "documents_requested": documents,
        "source_corpus_sha256": source_sha256,
        "source_corpus_bytes": source_bytes,
        "giant_component_fraction_requested": giant_component_fraction,
        "giant_component_documents_requested": giant_count,
        "byte_balance_weight": byte_balance_weight,
        "resource_sampler_enabled": resource_sampler_enabled,
        "sampler_interval_seconds": sampler_interval_seconds,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "status": "RUNNING",
    }
    preparation_started = time.perf_counter()
    verification_seconds = None
    manifest = None
    replay = None
    error = None
    preparation_cpu_started = time.process_time()
    preparation_cpu_seconds = None
    verification_cpu_seconds = None
    with _ResourceSampler(output, sampler_interval_seconds, enabled=resource_sampler_enabled) as sampler:
        try:
            manifest = prepare_shards(
                source,
                shard_root,
                train_fraction=train_fraction,
                validation_fraction=validation_fraction,
                split_strategy="group_aware_residual",
                byte_balance_weight=byte_balance_weight,
            )
            preparation_seconds = time.perf_counter() - preparation_started
            preparation_cpu_seconds = time.process_time() - preparation_cpu_started
            verification_started = time.perf_counter()
            verification_cpu_started = time.process_time()
            replay = verify_source_to_shards(source, shard_root)
            verification_seconds = time.perf_counter() - verification_started
            verification_cpu_seconds = time.process_time() - verification_cpu_started
            if (not replay.get("valid") or not replay.get("group_aware_verified")
                    or not replay.get("residual_allocation_verified")):
                raise RuntimeError("independent residual source-to-shard replay did not verify")
            report["status"] = "VALIDATED"
        except ValueError as exc:
            preparation_seconds = time.perf_counter() - preparation_started
            preparation_cpu_seconds = time.process_time() - preparation_cpu_started
            error = str(exc)
            if ("did not populate all partitions" in error
                    or "requires at least three components" in error):
                report["status"] = "FAILED_CLOSED_EMPTY_PARTITION"
            else:
                raise

    report.update({
        "preparation_seconds": preparation_seconds,
        "preparation_cpu_seconds": preparation_cpu_seconds,
        "verification_seconds": verification_seconds,
        "verification_cpu_seconds": verification_cpu_seconds,
        "peak_rss_bytes_process_high_water": _rss_high_water_bytes(),
        "peak_sqlite_file_bytes_sampled": sampler.peak_sqlite_bytes if resource_sampler_enabled else None,
        "sqlite_file_bytes_at_final_scan": sampler.final_sqlite_bytes if not resource_sampler_enabled else None,
        "sqlite_sampler_peak_measurement_available": resource_sampler_enabled,
        "sqlite_sampler_sample_count": sampler.sample_count,
        "sqlite_sampler_total_scan_seconds": sampler.scan_seconds,
        "sqlite_sampler_measurement_mode": "background_polling_peak" if resource_sampler_enabled else "single_final_scan_after_cleanup_not_a_peak",
        "error": error,
    })
    if manifest is not None:
        split = manifest["split"]
        allocation = split["residual_allocation"]
        generation = shard_root / "generations" / manifest["generation_id"]
        report.update({
            "generation_id": manifest["generation_id"],
            "component_count": split["component_count"],
            "largest_component_documents": split["largest_component_documents"],
            "largest_component_fraction": split["largest_component_documents"] / documents,
            "document_counts": manifest["document_counts"],
            "component_document_counts": split["component_document_counts"],
            "document_targets": allocation["document_targets"],
            "document_actual": allocation["document_actual"],
            "document_residual": allocation["document_residual"],
            "document_max_abs_residual_fraction": allocation["document_max_abs_residual_fraction"],
            "byte_targets": allocation["byte_targets"],
            "byte_actual": allocation["byte_actual"],
            "byte_residual": allocation["byte_residual"],
            "byte_max_abs_residual_fraction": allocation["byte_max_abs_residual_fraction"],
            "objective": allocation["objective"],
            "refinement_passes": allocation.get("refinement_passes", 0),
            "refinement_moves": allocation.get("refinement_moves", 0),
            "pairwise_refinement_passes": allocation.get("pairwise_refinement_passes", 0),
            "pairwise_refinement_moves": allocation.get("pairwise_refinement_moves", 0),
            "phase_seconds": allocation.get("phase_seconds", {}),
            "refinement_candidate_evaluations": allocation.get("refinement_candidate_evaluations", 0),
            "pairwise_candidate_evaluations": allocation.get("pairwise_candidate_evaluations", 0),
            "shard_bytes": {
                name: (generation / f"{name}.jsonl").stat().st_size
                for name in ("train", "validation", "test")
            },
            "independent_replay_verified": bool(replay and replay.get("residual_allocation_verified")),
            "replayed_component_count": replay.get("component_count") if replay else None,
        })
        if sum(report["document_actual"].values()) != documents:
            raise RuntimeError("residual benchmark lost or duplicated documents")
        if sum(report["byte_actual"].values()) != source_bytes:
            raise RuntimeError("residual benchmark byte totals do not conserve source bytes")
        if report["shard_bytes"] != report["byte_actual"]:
            raise RuntimeError("measured shard byte sizes differ from residual allocation byte totals")
    report_path = output / "residual_benchmark_report.json"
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
    parser.add_argument("--byte-balance-weight", type=float, default=0.5)
    parser.add_argument("--sampler-interval-seconds", type=float, default=0.01)
    parser.add_argument("--disable-resource-sampler", action="store_true")
    parser.add_argument("--expect-fail-closed", action="store_true")
    args = parser.parse_args(argv)
    result = run_benchmark(
        args.output_dir,
        documents=args.documents,
        giant_component_fraction=args.giant_component_fraction,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        byte_balance_weight=args.byte_balance_weight,
        resource_sampler_enabled=not args.disable_resource_sampler,
        sampler_interval_seconds=args.sampler_interval_seconds,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    expected = "FAILED_CLOSED_EMPTY_PARTITION" if args.expect_fail_closed else "VALIDATED"
    return 0 if result["status"] == expected else 2


if __name__ == "__main__":
    raise SystemExit(main())
