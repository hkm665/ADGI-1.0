"""Benchmark tokenizer vocabulary capacities on the full training partition."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None
import time

from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_tokenizer import ByteBPETokenizer


def _selected_documents(documents, limit):
    return sorted(
        documents,
        key=lambda item: hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
    )[:limit]


def _evaluate(tokenizer, documents):
    started = time.perf_counter()
    byte_count = 0
    token_count = 0
    base_byte_tokens = 0
    round_trip_documents = 0
    for document in documents:
        text = document.text
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids, errors="strict")
        if decoded == text:
            round_trip_documents += 1
        byte_count += len(text.encode("utf-8"))
        token_count += len(ids)
        base_byte_tokens += sum(1 for token_id in ids if 4 <= token_id < 260)
    elapsed = time.perf_counter() - started
    return {
        "documents": len(documents),
        "utf8_bytes": byte_count,
        "tokens_including_bos": token_count,
        "tokens_per_utf8_byte": round(token_count / byte_count, 6) if byte_count else 0.0,
        "base_byte_token_count": base_byte_tokens,
        "base_byte_token_share": round(base_byte_tokens / token_count, 6) if token_count else 0.0,
        "round_trip_documents": round_trip_documents,
        "round_trip_rate": round(round_trip_documents / len(documents), 6) if documents else 1.0,
        "encoding_and_decode_seconds": round(elapsed, 6),
    }


def benchmark(data, *, vocab_sizes, seed, validation_fraction, max_eval_documents, min_frequency, source_manifest_path=None):
    documents = load_text_documents(data)
    train_documents, validation_documents = split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    train_texts = [item.text for item in train_documents]
    train_bytes = sum(len(text.encode("utf-8")) for text in train_texts)
    train_eval = _selected_documents(train_documents, max_eval_documents)
    validation_eval = _selected_documents(validation_documents, max_eval_documents)
    manifest = None
    if source_manifest_path:
        manifest = json.loads(Path(source_manifest_path).read_text(encoding="utf-8"))

    results = []
    for requested_vocab_size in vocab_sizes:
        started = time.perf_counter()
        tokenizer = ByteBPETokenizer.train(
            train_texts,
            vocab_size=requested_vocab_size,
            min_frequency=min_frequency,
        )
        train_seconds = time.perf_counter() - started
        metadata_sha256 = hashlib.sha256(
            json.dumps(
                tokenizer.to_metadata(),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        train_metrics = _evaluate(tokenizer, train_eval)
        validation_metrics = _evaluate(tokenizer, validation_eval)
        try:
            peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) if resource else None
        except (AttributeError, OSError):
            peak_rss_kib = None
        results.append({
            "requested_vocab_size": requested_vocab_size,
            "actual_vocab_size": tokenizer.vocab_size,
            "learned_merge_count": len(tokenizer.merges),
            "train_seconds": round(train_seconds, 6),
            "train_tokens_per_utf8_byte": train_metrics["tokens_per_utf8_byte"],
            "validation_tokens_per_utf8_byte": validation_metrics["tokens_per_utf8_byte"],
            "train": train_metrics,
            "validation": validation_metrics,
            "tokenizer_metadata_sha256": metadata_sha256,
            "process_peak_rss_kib_after_candidate": peak_rss_kib,
        })
        del tokenizer
        gc.collect()

    return {
        "schema": "adgi-tokenizer-capacity-sweep-v1",
        "status": "tokenizer_only_no_model_training",
        "corpus": {
            "source_path": str(data),
            "documents": len(documents),
            "train_documents": len(train_documents),
            "validation_documents": len(validation_documents),
            "train_utf8_bytes": train_bytes,
            "validation_utf8_bytes": sum(
                len(item.text.encode("utf-8")) for item in validation_documents
            ),
            "training_mode": "full_training_partition_no_tokenizer_sample",
            "split_seed": seed,
            "validation_fraction": validation_fraction,
        },
        "evaluation": {
            "selection": "lowest_sha256_of_document_text",
            "max_documents_per_split": max_eval_documents,
            "min_frequency": min_frequency,
            "metrics_note": "Tokenization metrics on fixed held-out document subsets; not model loss, perplexity, generation quality, or capability.",
        },
        "source_rights_manifest": manifest,
        "candidates": results,
        "limitations": [
            "This is a tokenizer-only capacity sweep; no neural model was trained.",
            "OASST1 is an internal research pilot and is not approved for production training.",
            "The corpus is dialogue-dominated and English-heavy; it is not representative of general language.",
            "Tokenization efficiency alone does not establish the best model vocabulary size.",
            "Model embedding/output-head parameter costs and equal-compute language quality must be evaluated separately.",
        ],
    }


def markdown_report(report):
    lines = [
        "# ADGI Tokenizer Vocabulary Capacity Sweep",
        "",
        "Status: " + report["status"],
        "",
        "## Corpus",
        "",
        "- Training documents: " + str(report["corpus"]["train_documents"]),
        "- Validation documents: " + str(report["corpus"]["validation_documents"]),
        "- Training UTF-8 bytes: " + str(report["corpus"]["train_utf8_bytes"]),
        "- Training mode: full training partition; no tokenizer sample cap",
        "",
        "## Candidate results",
        "",
        "| Requested vocabulary | Actual vocabulary | Train seconds | Train tokens/byte | Validation tokens/byte | Validation byte-token share | Round-trip rate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["candidates"]:
        lines.append(
            "| {requested_vocab_size} | {actual_vocab_size} | {train_seconds:.3f} | "
            "{train_tokens_per_utf8_byte:.6f} | {validation_tokens_per_utf8_byte:.6f} | "
            "{byte_share:.6f} | {round_trip_rate:.3f} |".format(
                requested_vocab_size=item["requested_vocab_size"],
                actual_vocab_size=item["actual_vocab_size"],
                train_seconds=item["train_seconds"],
                train_tokens_per_utf8_byte=item["train_tokens_per_utf8_byte"],
                validation_tokens_per_utf8_byte=item["validation_tokens_per_utf8_byte"],
                byte_share=item["validation"]["base_byte_token_share"],
                round_trip_rate=item["validation"]["round_trip_rate"],
            )
        )
    lines += ["", "## Limitations", ""]
    lines.extend("- " + item for item in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    parser.add_argument("--vocab-sizes", required=True, help="comma-separated candidate capacities")
    parser.add_argument("--source-manifest")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-eval-documents", type=int, default=32)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        vocab_sizes = sorted(set(int(value.strip()) for value in args.vocab_sizes.split(",") if value.strip()))
    except ValueError:
        parser.error("--vocab-sizes must be comma-separated integers")
    if not vocab_sizes or any(size < ByteBPETokenizer.BASE_VOCAB_SIZE for size in vocab_sizes):
        parser.error("every --vocab-sizes candidate must be at least 260")
    if args.max_eval_documents < 1:
        parser.error("--max-eval-documents must be positive")
    if args.min_frequency < 2:
        parser.error("--min-frequency must be at least two")

    report = benchmark(
        args.data,
        vocab_sizes=vocab_sizes,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        max_eval_documents=args.max_eval_documents,
        min_frequency=args.min_frequency,
        source_manifest_path=args.source_manifest,
    )
    json_path = Path(args.output_json)
    markdown_path = Path(args.output_markdown)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown_report(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "train_documents": report["corpus"]["train_documents"],
        "train_utf8_bytes": report["corpus"]["train_utf8_bytes"],
        "candidates": [
            {
                "requested_vocab_size": item["requested_vocab_size"],
                "actual_vocab_size": item["actual_vocab_size"],
                "train_seconds": item["train_seconds"],
                "validation_tokens_per_utf8_byte": item["validation_tokens_per_utf8_byte"],
            }
            for item in report["candidates"]
        ],
        "output_json": str(json_path),
        "output_markdown": str(markdown_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
