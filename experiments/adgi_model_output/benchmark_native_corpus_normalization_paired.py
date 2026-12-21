"""Paired same-process ablation of the ASCII NFC-boundary fast path.

One deterministic source corpus is generated once. Baseline and optimized
normalizers then prepare it in alternating order over fresh output directories.
Every run is independently replay-verified; timings include full preparation
and expose pass-1 ingest/grouping time separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import tempfile
import time

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import generate_synthetic_corpus
from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards
import adgi.streaming_normalization as normalization


def _legacy_safe_boundary(segment: list[str], char: str) -> bool:
    if not segment:
        return False
    if normalization.unicodedata.combining(char) != 0:
        return False
    pending = "".join(segment)
    normalized_char = normalization.unicodedata.normalize("NFC", char)
    if not normalized_char or normalization.unicodedata.combining(normalized_char[0]) != 0:
        return False
    return (
        normalization.unicodedata.normalize("NFC", pending + char)
        == normalization.unicodedata.normalize("NFC", pending) + normalized_char
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_one(source: Path, out: Path, mode: str) -> dict:
    normalization._is_safe_boundary = (
        _legacy_safe_boundary if mode == "baseline" else _optimized_safe_boundary
    )
    started, cpu_started = time.perf_counter(), time.process_time()
    manifest = prepare_shards(
        source, out, split_strategy="group_aware_residual",
        residual_digest_strategy="batched",
    )
    wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
    replay = verify_source_to_shards(source, out)
    if not replay.get("valid") or not replay.get("group_aware_verified") or not replay.get("residual_allocation_verified"):
        raise RuntimeError(f"{mode} independent replay failed")
    stages = (manifest.get("runtime_diagnostics") or {}).get("stage_seconds") or {}
    return {
        "mode": mode,
        "preparation_wall_seconds": wall,
        "preparation_cpu_seconds": cpu,
        "pass1_ingest_and_grouping_seconds": stages.get("pass1_ingest_and_grouping"),
        "pass2_shard_and_provenance_write_seconds": stages.get("pass2_shard_and_provenance_write"),
        "component_assignment_and_digest_seconds": stages.get("component_assignment_and_digest"),
        "independent_replay_verified": True,
        "document_counts": manifest.get("document_counts"),
        "shard_hashes": {name: _sha256(out / f"{name}.jsonl") for name in ("train", "validation", "test")},
    }


def _optimized_safe_boundary(segment: list[str], char: str) -> bool:
    # Preserve the implementation under test without importing it indirectly.
    if not segment:
        return False
    if char.isascii():
        return True
    if normalization.unicodedata.combining(char) != 0:
        return False
    pending = "".join(segment)
    normalized_char = normalization.unicodedata.normalize("NFC", char)
    if not normalized_char or normalization.unicodedata.combining(normalized_char[0]) != 0:
        return False
    return (
        normalization.unicodedata.normalize("NFC", pending + char)
        == normalization.unicodedata.normalize("NFC", pending) + normalized_char
    )


def _paired_shard_hashes_match(runs: list[dict], repeats: int) -> bool:
    """Require exact train/validation/test output equality for every pair."""
    for pair in range(1, repeats + 1):
        baseline = [r for r in runs if r.get("pair") == pair and r.get("mode") == "baseline"]
        optimized = [r for r in runs if r.get("pair") == pair and r.get("mode") == "optimized"]
        if len(baseline) != 1 or len(optimized) != 1:
            return False
        if baseline[0].get("shard_hashes") != optimized[0].get("shard_hashes"):
            return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=100_000)
    parser.add_argument("--giant-component-fraction", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.documents < 2 or args.repeats < 3:
        raise ValueError("use at least two documents and three paired repeats")
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    source = root / "paired_source.jsonl"
    source_sha, source_bytes, giant_count = generate_synthetic_corpus(
        source, documents=args.documents,
        giant_component_fraction=args.giant_component_fraction,
    )
    if _sha256(source) != source_sha:
        raise RuntimeError("generated source fingerprint mismatch")

    runs = []
    # Alternate which implementation runs first to reduce order/cache bias.
    for index in range(args.repeats):
        order = ("baseline", "optimized") if index % 2 == 0 else ("optimized", "baseline")
        for mode in order:
            result = _run_one(source, root / f"run-{index + 1}-{mode}", mode)
            result["pair"] = index + 1
            runs.append(result)

    baseline = [r for r in runs if r["mode"] == "baseline"]
    optimized = [r for r in runs if r["mode"] == "optimized"]
    def summary(key):
        b = [r[key] for r in baseline]
        o = [r[key] for r in optimized]
        return {
            "baseline_median": statistics.median(b),
            "optimized_median": statistics.median(o),
            "optimized_over_baseline": statistics.median(o) / statistics.median(b),
            "paired_ratios": [o[i] / b[i] for i in range(len(b))],
        }
    report = {
        "schema": "adgi-v6-normalization-paired-ablation-v1",
        "input_kind": "synthetic_only",
        "documents": args.documents,
        "giant_component_fraction": args.giant_component_fraction,
        "giant_component_documents": giant_count,
        "source_corpus_sha256": source_sha,
        "source_corpus_bytes": source_bytes,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repeats": args.repeats,
        "all_runs_independently_replayed": all(r["independent_replay_verified"] for r in runs),
        "shard_hashes_match_within_each_pair": _paired_shard_hashes_match(runs, args.repeats),
        "preparation_wall": summary("preparation_wall_seconds"),
        "preparation_cpu": summary("preparation_cpu_seconds"),
        "pass1_ingest_and_grouping": summary("pass1_ingest_and_grouping_seconds"),
        "pass2_shard_and_provenance_write": summary("pass2_shard_and_provenance_write_seconds"),
        "component_assignment_and_digest": summary("component_assignment_and_digest_seconds"),
        "runs": runs,
    }
    if not report["shard_hashes_match_within_each_pair"]:
        raise RuntimeError("baseline and optimized shard hashes differ")
    (root / "normalization_paired_ablation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
