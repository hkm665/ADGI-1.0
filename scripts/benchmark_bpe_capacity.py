#!/usr/bin/env python3
"""Benchmark BPE capacity on a pinned corpus using train-only tokenizer fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from pathlib import Path

# Executed as a script, Python otherwise places only scripts/ on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adgi.native_data import load_text_documents, split_text_documents, document_ids_fingerprint
from adgi.native_tokenizer import ByteBPETokenizer
from audit_oasst1_corpus import sha256_file


def _sha256_texts(documents) -> str:
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.document_id):
        for value in (document.document_id, document.text):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def run(documents_path: Path, manifest_path: Path, output_dir: Path, capacities: list[int], seed: int = 17) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_docs_sha = sha256_file(documents_path)
    if actual_docs_sha != manifest.get("documents_sha256"):
        raise SystemExit("documents SHA-256 mismatch against pinned source manifest")
    if not capacities or any(isinstance(value, bool) or value < ByteBPETokenizer.BASE_VOCAB_SIZE for value in capacities):
        raise ValueError("capacities must be integers >= the 260-token byte vocabulary")
    capacities = sorted(set(capacities))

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
    for requested_capacity in capacities:
        actual_capacity = min(requested_capacity, maximum_tokenizer.vocab_size)
        prefix_merges = maximum_tokenizer.merges[: actual_capacity - ByteBPETokenizer.BASE_VOCAB_SIZE]
        tokenizer = ByteBPETokenizer(prefix_merges)

        def measure(partition):
            byte_count = 0
            token_count = 0
            start_time = time.perf_counter()
            for document in partition:
                raw_bytes = len(document.text.encode("utf-8"))
                byte_count += raw_bytes
                token_count += len(tokenizer.encode(document.text, add_bos=False))
            elapsed = time.perf_counter() - start_time
            return {
                "documents": len(partition),
                "utf8_bytes": byte_count,
                "tokens": token_count,
                "tokens_per_byte": token_count / byte_count if byte_count else None,
                "bytes_per_token": byte_count / token_count if token_count else None,
                "byte_to_token_reduction_percent": (1 - token_count / byte_count) * 100 if byte_count else None,
                "encode_seconds": round(elapsed, 4),
                "encode_bytes_per_second": round(byte_count / elapsed, 2) if elapsed else None,
                "encode_tokens_per_second": round(token_count / elapsed, 2) if elapsed else None,
            }

        rows.append({
            "requested_vocab_size": requested_capacity,
            "actual_vocab_size": tokenizer.vocab_size,
            "train": measure(train),
            "validation": measure(validation),
        })

    report = {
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
            f"{validation['bytes_per_token']:.3f} | {validation['encode_bytes_per_second'] / 1_000_000:.3f} |"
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
    args = parser.parse_args()
    report = run(args.documents, args.manifest, args.output_dir, args.capacities, args.seed)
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
            }
            for row in report["capacity_results"]
        ],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
