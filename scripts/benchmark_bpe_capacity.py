#!/usr/bin/env python3
"""Benchmark BPE capacity on a pinned corpus using train-only tokenizer fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import statistics
import sys
import time
from pathlib import Path

# Executed as a script, Python otherwise places only scripts/ on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adgi.native_data import load_text_documents, split_text_documents, document_ids_fingerprint
from adgi.native_tokenizer import ByteBPETokenizer
from audit_oasst1_corpus import script_bucket, sha256_file


def _sha256_texts(documents) -> str:
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.document_id):
        for value in (document.document_id, document.text):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def run(documents_path: Path, manifest_path: Path, output_dir: Path, capacities: list[int], seed: int = 17, timing_repeats: int = 3, warmup_passes: int = 1) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_docs_sha = sha256_file(documents_path)
    if actual_docs_sha != manifest.get("documents_sha256"):
        raise SystemExit("documents SHA-256 mismatch against pinned source manifest")
    if not capacities or any(isinstance(value, bool) or value < ByteBPETokenizer.BASE_VOCAB_SIZE for value in capacities):
        raise ValueError("capacities must be integers >= the 260-token byte vocabulary")
    capacities = sorted(set(capacities))
    if isinstance(timing_repeats, bool) or timing_repeats < 1:
        raise ValueError("timing_repeats must be >= 1")
    if isinstance(warmup_passes, bool) or warmup_passes < 0:
        raise ValueError("warmup_passes must be >= 0")

    documents = load_text_documents(str(documents_path))
    train, validation = split_text_documents(documents, validation_fraction=0.1, seed=seed)
    if not train or not validation:
        raise ValueError("document split must contain both train and validation documents")
    train_texts = [item.text for item in train]
    max_capacity = capacities[-1]

    start = time.perf_counter()
    maximum_tokenizer = ByteBPETokenizer.train(
        train_texts, vocab_size=max_capacity, min_frequency=2
    )
    training_seconds = time.perf_counter() - start

    train_bytes = sum(len(item.text.encode("utf-8")) for item in train)
    validation_bytes = sum(len(item.text.encode("utf-8")) for item in validation)
    rows = []
    capacity_order = list(capacities)
    random.Random(seed).shuffle(capacity_order)
    for requested_capacity in capacity_order:
        actual_capacity = min(requested_capacity, maximum_tokenizer.vocab_size)
        prefix_merges = maximum_tokenizer.merges[: actual_capacity - ByteBPETokenizer.BASE_VOCAB_SIZE]
        tokenizer = ByteBPETokenizer(prefix_merges)

        def measure(partition):
            byte_count = sum(len(document.text.encode("utf-8")) for document in partition)
            token_count = sum(len(tokenizer.encode(document.text, add_bos=False)) for document in partition)
            for _ in range(warmup_passes):
                for document in partition[: min(100, len(partition))]:
                    tokenizer.encode(document.text, add_bos=False)
            elapsed_samples = []
            for _ in range(timing_repeats):
                start_time = time.perf_counter()
                for document in partition:
                    tokenizer.encode(document.text, add_bos=False)
                elapsed_samples.append(time.perf_counter() - start_time)
            median_elapsed = statistics.median(elapsed_samples)
            return {
                "documents": len(partition),
                "utf8_bytes": byte_count,
                "tokens": token_count,
                "tokens_per_byte": token_count / byte_count if byte_count else None,
                "bytes_per_token": byte_count / token_count if token_count else None,
                "byte_to_token_reduction_percent": (1 - token_count / byte_count) * 100 if byte_count else None,
                "timing_repeats": timing_repeats,
                "warmup_passes": warmup_passes,
                "encode_seconds_median": round(median_elapsed, 4),
                "encode_seconds_all": [round(value, 4) for value in elapsed_samples],
                "encode_bytes_per_second_median": round(byte_count / median_elapsed, 2) if median_elapsed else None,
                "encode_tokens_per_second_median": round(token_count / median_elapsed, 2) if median_elapsed else None,
            }

        script_run_counts = {}
        for document in validation:
            current_bucket = None
            run_text = []
            def flush_run():
                if not run_text:
                    return
                text_value = "".join(run_text)
                values = script_run_counts.setdefault(current_bucket, {"utf8_bytes": 0, "tokens": 0, "runs": 0})
                values["utf8_bytes"] += len(text_value.encode("utf-8"))
                values["tokens"] += len(tokenizer.encode(text_value, add_bos=False))
                values["runs"] += 1
                run_text.clear()
            for char in document.text:
                bucket = script_bucket(char)
                if current_bucket is not None and bucket != current_bucket:
                    flush_run()
                current_bucket = bucket
                run_text.append(char)
            flush_run()
        for values in script_run_counts.values():
            values["tokens_per_byte"] = values["tokens"] / values["utf8_bytes"] if values["utf8_bytes"] else None

        rows.append({
            "requested_vocab_size": requested_capacity,
            "actual_vocab_size": tokenizer.vocab_size,
            "train": measure(train),
            "validation": measure(validation),
            "validation_by_contiguous_unicode_script_run": script_run_counts,
        })

    report = {
        "timing_protocol": {"capacity_order": capacity_order, "warmup_passes": warmup_passes, "timing_repeats": timing_repeats, "summary": "median"},
        "schema": "adgi-bpe-capacity-benchmark-v1",
        "scope": "selected OASST1 pilot documents; not full OASST1 and not production corpus approval",
        "source": {
            "source_revision": manifest.get("source_revision"),
            "source_archive_sha256": manifest.get("source_archive_sha256"),
            "documents_sha256": actual_docs_sha,
            "training_eligibility": manifest.get("training_eligibility"),
            "production_training_eligibility": manifest.get("production_training_eligibility"),
        },
        "split": {
            "seed": seed,
            "validation_fraction": 0.1,
            "train_documents": len(train),
            "validation_documents": len(validation),
            "train_document_ids_sha256": document_ids_fingerprint(train),
            "validation_document_ids_sha256": document_ids_fingerprint(validation),
            "train_text_sha256": _sha256_texts(train),
            "validation_text_sha256": _sha256_texts(validation),
            "train_utf8_bytes": train_bytes,
            "validation_utf8_bytes": validation_bytes,
        },
        "tokenizer_fit": {
            "algorithm": "existing incremental ByteBPE implementation",
            "fit_partition": "train only",
            "fit_documents": len(train),
            "fit_utf8_bytes": train_bytes,
            "requested_max_vocab_size": max_capacity,
            "actual_max_vocab_size": maximum_tokenizer.vocab_size,
            "min_frequency": 2,
            "fit_seconds": round(training_seconds, 4),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "merge_count": len(maximum_tokenizer.merges),
            "merge_table_sha256": hashlib.sha256(
                json.dumps(maximum_tokenizer.to_metadata()["merges"], separators=(",", ":")).encode("ascii")
            ).hexdigest(),
        },
        "capacity_results": rows,
        "interpretation": [
            "One maximum-capacity tokenizer is trained once; smaller capacities use exact prefixes of the same deterministic merge table.",
            "Fit time and peak RSS are for the maximum-capacity fit, not independent per-capacity fits.",
            "Validation documents are never used to fit merges.",
            "Throughput uses a seeded randomized capacity order, warmup passes, and repeated full-partition timings summarized by the median.",
            "Per-script diagnostics tokenize contiguous Unicode-script runs separately; cross-script merges are not counted, and script labels are not language identification.",
            "This measures compression and tokenizer throughput, not downstream model quality.",
            "The corpus is a selected internal research pilot; this benchmark does not approve it for production training.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bpe-capacity-benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# ADGI BPE capacity benchmark",
        "",
        "**Scope:** selected OASST1 pilot documents only; not full OASST1 and not production approval.",
        "",
        f"- Source documents SHA-256: `{actual_docs_sha}`",
        f"- Train / validation documents: {len(train):,} / {len(validation):,}",
        f"- Train / validation bytes: {train_bytes:,} / {validation_bytes:,}",
        f"- Maximum requested / actual vocabulary: {max_capacity:,} / {maximum_tokenizer.vocab_size:,}",
        f"- Maximum tokenizer fit time: {training_seconds:.2f}s",
        f"- Timing protocol: {warmup_passes} warmup pass(es), {timing_repeats} repeats, median reported.",
        f"- Process peak RSS: {report['tokenizer_fit']['process_peak_rss_kib']:,} KiB",
        "",
        "| Requested vocab | Actual vocab | Train tokens/byte | Validation tokens/byte | Validation bytes/token | Validation encode MB/s |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        validation = item["validation"]
        lines.append(
            f"| {item['requested_vocab_size']:,} | {item['actual_vocab_size']:,} | "
            f"{item['train']['tokens_per_byte']:.4f} | {validation['tokens_per_byte']:.4f} | "
            f"{validation['bytes_per_token']:.3f} | {validation['encode_bytes_per_second_median'] / 1_000_000:.3f} |"
        )
    lines += ["", "## Interpretation limits", ""]
    lines.extend(f"- {value}" for value in report["interpretation"])
    (output_dir / "bpe-capacity-benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capacities", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--warmup-passes", type=int, default=1)
    args = parser.parse_args()
    report = run(args.documents, args.manifest, args.output_dir, args.capacities, args.seed, args.timing_repeats, args.warmup_passes)
    print(json.dumps({
        "train_documents": report["split"]["train_documents"],
        "validation_documents": report["split"]["validation_documents"],
        "fit_seconds": report["tokenizer_fit"]["fit_seconds"],
        "actual_max_vocab_size": report["tokenizer_fit"]["actual_max_vocab_size"],
        "results": [
            {
                "requested_vocab_size": row["requested_vocab_size"],
                "actual_vocab_size": row["actual_vocab_size"],
                "validation_tokens_per_byte": row["validation"]["tokens_per_byte"],
                "validation_encode_MB_s_median": row["validation"]["encode_bytes_per_second_median"] / 1_000_000,
                "validation_by_script": row["validation_by_contiguous_unicode_script_run"],
            }
            for row in report["capacity_results"]
        ],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
