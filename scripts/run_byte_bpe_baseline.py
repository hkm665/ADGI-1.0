#!/usr/bin/env python3
"""Run a from-scratch BPE-vs-byte baseline on one pinned corpus.

This is an equal-raw-corpus / equal-epoch comparison, NOT a FLOP-matched
comparison. The report makes token exposure, optimizer steps, byte-context
coverage, wall time and memory explicit so results cannot be over-interpreted.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from io import StringIO

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.native_data import (
    TokenBlockDataset,
    collate_token_blocks,
    load_text_documents,
    split_text_documents,
)
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


def restore_tokenizer(metadata):
    if isinstance(metadata, dict) and metadata.get("kind") == ByteTokenizer.kind:
        return ByteTokenizer.from_metadata(metadata)
    return ByteBPETokenizer.from_metadata(metadata)


def content_bytes_in_block(tokenizer, block):
    """Count UTF-8 content bytes, excluding BOS/EOS/PAD/UNK controls."""
    total = 0
    for token_id in block:
        token_id = int(token_id)
        if token_id < 4:
            continue
        if isinstance(tokenizer, ByteTokenizer):
            total += 1
        else:
            total += len(tokenizer._pieces[token_id])
    return total


def target_content_bytes(tokenizer, block):
    """Count only UTF-8 content bytes represented by next-token targets.

    Position zero is the conditioning token and EOS/PAD/BOS/UNK are control
    tokens, so neither contributes to the bits-per-byte denominator.
    """
    return content_bytes_in_block(tokenizer, block[1:])


def _context_coverage(dataset, tokenizer):
    values = [
        content_bytes_in_block(tokenizer, block)
        for block in dataset.blocks
    ]
    values.sort()
    if not values:
        return {"block_count": 0, "mean_utf8_bytes_per_block": 0.0,
                "median_utf8_bytes_per_block": 0, "p95_utf8_bytes_per_block": 0}
    p95_index = min(len(values) - 1, math.ceil(0.95 * len(values)) - 1)
    return {
        "block_count": len(values),
        "mean_utf8_bytes_per_block": sum(values) / len(values),
        "median_utf8_bytes_per_block": median(values),
        "p95_utf8_bytes_per_block": values[p95_index],
    }


def evaluate_bits_per_byte(checkpoint: Path, data_path: str, *,
                           seed: int, validation_fraction: float,
                           max_seq_len: int, batch_size: int = 4) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokenizer = restore_tokenizer(payload["tokenizer_metadata"])
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    model.load_state_dict(payload["model_state"])
    model.eval()

    documents = load_text_documents(data_path)
    _, validation_documents = split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    dataset = TokenBlockDataset(
        validation_documents, tokenizer=tokenizer, max_seq_len=max_seq_len
    )
    language_by_document = {
        document.document_id: _language_bucket(document.text)
        for document in validation_documents
    }
    totals = {
        key: {"nll_nats": 0.0, "utf8_bytes": 0, "target_tokens": 0, "blocks": 0}
        for key in ("zh", "en", "mixed", "other")
    }
    for bucket in ("zh", "en", "mixed", "other"):
        indices = [
            index for index, document_id in enumerate(dataset.document_ids)
            if language_by_document[document_id] == bucket
        ]
        if not indices:
            continue
        loader = DataLoader(
            Subset(dataset, indices), batch_size=batch_size, shuffle=False,
            collate_fn=collate_token_blocks, num_workers=0,
        )
        offset = 0
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"]
                labels = batch["labels"].clone()
                byte_count = 0
                actual_indices = indices[offset:offset + ids.shape[0]]
                for row, dataset_index in enumerate(actual_indices):
                    block = dataset.blocks[dataset_index]
                    if block and block[-1] == tokenizer.EOS:
                        labels[row, len(block) - 1] = -100
                    # Next-token loss predicts block[1:], not block[0].
                    # Count only target-side UTF-8 bytes; EOS is a control token.
                    byte_count += target_content_bytes(tokenizer, block)
                output = model(
                    input_ids=ids,
                    labels=labels,
                    attention_mask=batch["attention_mask"],
                )
                if int(output["loss_token_count"]) <= 0 or byte_count <= 0:
                    raise RuntimeError("held-out batch has no content targets or UTF-8 bytes")
                item = totals[bucket]
                item["nll_nats"] += float(output["loss_sum"].item())
                item["utf8_bytes"] += byte_count
                item["target_tokens"] += int(output["loss_token_count"])
                item["blocks"] += len(actual_indices)
                offset += len(actual_indices)
        if offset != len(indices):
            raise RuntimeError("held-out evaluation did not consume every block")

    result = {}
    for language, item in totals.items():
        result[language] = {
            **item,
            "bits_per_byte": (
                item["nll_nats"] / (math.log(2.0) * item["utf8_bytes"])
                if item["utf8_bytes"] else None
            ),
        }
    nll = sum(item["nll_nats"] for item in totals.values())
    byte_count = sum(item["utf8_bytes"] for item in totals.values())
    result["all"] = {
        "nll_nats": nll,
        "utf8_bytes": byte_count,
        "target_tokens": sum(item["target_tokens"] for item in totals.values()),
        "blocks": sum(item["blocks"] for item in totals.values()),
        "bits_per_byte": nll / (math.log(2.0) * byte_count) if byte_count else None,
    }
    result["context_coverage"] = _context_coverage(dataset, tokenizer)
    return result


def _language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    if cjk and latin and max(cjk, latin) < 2 * min(cjk, latin):
        return "mixed"
    return "zh" if cjk > latin else "en"


def _parse_variant(value: str):
    if value == "byte":
        return {"name": "byte", "tokenizer_type": "byte", "vocab_size": 260}
    if value.startswith("bpe-"):
        vocab_size = int(value.split("-", 1)[1])
        if vocab_size < 260:
            raise ValueError("BPE vocabulary size must be at least 260")
        return {"name": value, "tokenizer_type": "bpe", "vocab_size": vocab_size}
    raise ValueError(f"unsupported variant {value!r}; use byte or bpe-VOCAB_SIZE")


def _worker(args) -> int:
    from adgi.native_pretrain import main as pretrain_main

    variant = _parse_variant(args.variant)
    checkpoint = Path(args.output)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "--data", args.data, "--output", str(checkpoint),
        "--tokenizer-type", variant["tokenizer_type"],
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--max-seq-len", str(args.max_seq_len),
        "--validation-fraction", str(args.validation_fraction),
        "--seed", str(args.seed), "--learning-rate", str(args.learning_rate),
        "--warmup-steps", str(args.warmup_steps),
        "--d-model", str(args.d_model), "--layers", str(args.layers),
        "--heads", str(args.heads), "--kv-heads", str(args.kv_heads),
        "--d-ff", str(args.d_ff),
        "--tokenizer-vocab-size", str(variant["vocab_size"]),
        "--tokenizer-sample-bytes", str(args.sample_bytes),
        "--tokenizer-sample-seed", str(args.seed),
        "--language-sampling", "none", "--device", args.device,
    ]
    captured = StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(captured):
        pretrain_main(argv)
    elapsed = time.perf_counter() - started
    report = json.loads(captured.getvalue())
    if report.get("status") != "training_completed":
        raise RuntimeError(f"{variant['name']} training incomplete: {report.get('status')}")

    documents = load_text_documents(args.data)
    train_docs, validation_docs = split_text_documents(
        documents, validation_fraction=args.validation_fraction, seed=args.seed
    )
    train_bytes = sum(len(doc.text.encode("utf-8")) for doc in train_docs)
    validation_bytes = sum(len(doc.text.encode("utf-8")) for doc in validation_docs)
    train_dataset = TokenBlockDataset(
        train_docs, tokenizer=restore_tokenizer(report["tokenizer"]),
        max_seq_len=args.max_seq_len,
    )
    train_context_coverage = _context_coverage(
        train_dataset, restore_tokenizer(report["tokenizer"])
    )
    bpb = evaluate_bits_per_byte(
        checkpoint, args.data, seed=args.seed,
        validation_fraction=args.validation_fraction,
        max_seq_len=args.max_seq_len, batch_size=args.batch_size,
    )
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    train_targets = sum(
        int(item.get("target_token_count", 0)) for item in report["history"]
    )
    result = {
        "variant": variant,
        "checkpoint": str(checkpoint),
        "training_seconds_including_tokenizer_and_setup": elapsed,
        "max_rss_kib": rss_kib,
        "parameter_count": report["parameter_count"],
        "global_step": report["global_step"],
        "completed_epochs": report["completed_epochs"],
        "train_target_tokens": train_targets,
        "train_utf8_bytes": train_bytes,
        "validation_utf8_bytes": validation_bytes,
        "train_bytes_per_target_token": train_bytes / train_targets if train_targets else None,
        "train_raw_bytes_per_second": train_bytes / elapsed if elapsed > 0 else None,
        "optimizer_steps_per_epoch": report["global_step"] / args.epochs if args.epochs else None,
        "train_context_utf8_bytes_per_block": train_context_coverage,
        "train_document_count": len(train_docs),
        "validation_document_count": len(validation_docs),
        "train_loss_by_epoch": [
            {"epoch": item["epoch"], "loss": item["train_loss"]}
            for item in report["history"]
        ],
        "validation_bits_per_byte": bpb,
        "tokenizer": report["tokenizer"],
        "tokenizer_sampling": report["tokenizer_sampling"],
        "corpus": report["corpus"],
        "model_config": report["model_config"],
        "fairness_note": (
            "Same raw documents, deterministic split, full-epoch byte exposure, "
            "model width/depth, optimizer settings and token context length. "
            "Raw-byte context coverage and optimizer steps differ by tokenizer; "
            "this is not FLOP-matched and not equal-context. FLOPs are not measured "
            "by this first-pass baseline."
        ),
    }
    Path(args.result).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "variant": variant,
        "global_step": result["global_step"],
        "train_target_tokens": train_targets,
        "train_utf8_bytes": train_bytes,
        "validation_bits_per_byte": bpb["all"]["bits_per_byte"],
        "training_seconds": elapsed,
        "max_rss_kib": rss_kib,
    }, ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variants", default="bpe-4096,byte")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--sample-bytes", type=int, default=200000)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worker-variant")
    parser.add_argument("--output")
    parser.add_argument("--result")
    args = parser.parse_args(argv)

    if args.worker_variant:
        if not args.output or not args.result:
            parser.error("worker mode requires --output and --result")
        args.variant = args.worker_variant
        return _worker(args)

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    if len(variants) != len(set(variants)) or not variants:
        parser.error("variants must be non-empty and unique")
    for item in variants:
        _parse_variant(item)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for variant in variants:
        checkpoint = output_dir / f"{variant}.pt"
        result_path = output_dir / f"{variant}-result.json"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--data", args.data, "--output-dir", str(output_dir),
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
            "--max-seq-len", str(args.max_seq_len),
            "--validation-fraction", str(args.validation_fraction),
            "--seed", str(args.seed), "--learning-rate", str(args.learning_rate),
            "--warmup-steps", str(args.warmup_steps),
            "--sample-bytes", str(args.sample_bytes),
            "--d-model", str(args.d_model), "--layers", str(args.layers),
            "--heads", str(args.heads), "--kv-heads", str(args.kv_heads),
            "--d-ff", str(args.d_ff), "--device", args.device,
            "--worker-variant", variant, "--output", str(checkpoint),
            "--result", str(result_path),
        ]
        subprocess.run(command, check=True, cwd=ROOT)
        results.append(json.loads(result_path.read_text(encoding="utf-8")))

    reference = results[0]["corpus"]
    invariant_keys = (
        "corpus_fingerprint", "document_count", "train_document_count",
        "validation_document_count", "seed", "validation_fraction",
        "cognitive_context_enabled", "max_context_tokens", "max_seq_len",
        "language_sampling", "context_document_count", "context_item_count",
    )
    for item in results[1:]:
        if any(item["corpus"].get(key) != reference.get(key) for key in invariant_keys):
            raise RuntimeError("corpus/split invariants changed between tokenizer variants")
        if item["train_utf8_bytes"] != results[0]["train_utf8_bytes"]:
            raise RuntimeError("raw UTF-8 train exposure changed between tokenizer variants")
        if item["validation_utf8_bytes"] != results[0]["validation_utf8_bytes"]:
            raise RuntimeError("raw UTF-8 validation exposure changed between tokenizer variants")

    summary = {
        "status": "byte_bpe_baseline_completed",
        "experiment": "native_12l_from_scratch_bpe_vs_byte_equal_raw_corpus_exposure",
        "training_budget": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_seq_len": args.max_seq_len,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "seed": args.seed,
            "tokenizer_sample_bytes": args.sample_bytes,
            "budget_interpretation": (
                "Same raw train documents and full-epoch byte exposure; "
                "optimizer steps, target tokens, raw-byte context coverage, "
                "FLOPs and wall time are measured and allowed to differ."
            ),
        },
        "runs": results,
    }
    report_path = output_dir / "byte-bpe-baseline-report.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": summary["status"], "report": str(report_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
