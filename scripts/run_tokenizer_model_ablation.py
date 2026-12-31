#!/usr/bin/env python3
"""Run a controlled, from-scratch tokenizer/model vocabulary screening ablation.

Each vocabulary gets a fresh native 12-layer model and optimizer. The same
corpus split, tokenizer-fit sample, epoch count, sequence length, batch size,
seed, and optimizer settings are used. The script reports byte-normalized
held-out NLL with terminal EOS excluded, plus actual training exposure and
runtime. This is a screening experiment, not a production training recipe.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from io import StringIO

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.native_data import TokenBlockDataset, load_text_documents, split_text_documents, collate_token_blocks
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model


def _document_language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if chr(0x3400) <= char <= chr(0x9fff))
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    if cjk and latin and max(cjk, latin) < 2 * min(cjk, latin):
        return "mixed"
    return "zh" if cjk > latin else "en"


def _evaluate_bpb(checkpoint: Path, data_path: str, *, seed: int, validation_fraction: float, max_seq_len: int) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokenizer = ByteBPETokenizer.from_metadata(payload["tokenizer_metadata"])
    model = build_model(NativeTransformerConfig(**payload["model_config"]))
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
        document.document_id: _document_language_bucket(document.text)
        for document in validation_documents
    }
    totals = {
        key: {"nll_nats": 0.0, "utf8_bytes": 0, "target_tokens": 0, "blocks": 0}
        for key in ("zh", "en", "mixed", "other")
    }
    # Group by source-document language, then batch blocks. This avoids
    # misclassifying fragments that begin/end inside a UTF-8 code point and
    # avoids thousands of single-block model forward calls.
    for bucket in ("zh", "en", "mixed", "other"):
        indices = [
            index for index, document_id in enumerate(dataset.document_ids)
            if language_by_document[document_id] == bucket
        ]
        if not indices:
            continue
        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=4,
            shuffle=False,
            collate_fn=collate_token_blocks,
            num_workers=0,
        )
        offset = 0
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"]
                labels = batch["labels"].clone()
                attention_mask = batch["attention_mask"]
                byte_count = 0
                actual_indices = indices[offset:offset + ids.shape[0]]
                for row, dataset_index in enumerate(actual_indices):
                    block = dataset.blocks[dataset_index]
                    length = len(block)
                    # EOS marks document boundary, not a UTF-8 byte.
                    if block[-1] == tokenizer.EOS:
                        labels[row, length - 1] = -100
                    byte_count += sum(
                        len(tokenizer._pieces[token_id])
                        for token_id in block[1:]
                        if token_id >= 4
                    )
                output = model(
                    input_ids=ids,
                    labels=labels,
                    attention_mask=attention_mask,
                )
                count = int(output["loss_token_count"])
                if count <= 0 or byte_count <= 0:
                    raise RuntimeError("held-out batch has no content targets or UTF-8 bytes")
                item = totals[bucket]
                item["nll_nats"] += float(output["loss_sum"].item())
                item["utf8_bytes"] += byte_count
                item["target_tokens"] += count
                item["blocks"] += len(actual_indices)
                offset += len(actual_indices)
            if offset != len(indices):
                raise RuntimeError("held-out evaluation did not consume every block")
    result = {}
    for key, item in totals.items():
        result[key] = {
            **item,
            "bits_per_byte": (
                item["nll_nats"] / (math.log(2.0) * item["utf8_bytes"])
                if item["utf8_bytes"] else None
            ),
            "mean_nll_nats_per_content_token": (
                item["nll_nats"] / item["target_tokens"]
                if item["target_tokens"] else None
            ),
        }
    all_nll = sum(item["nll_nats"] for item in totals.values())
    all_bytes = sum(item["utf8_bytes"] for item in totals.values())
    result["all"] = {
        "nll_nats": all_nll,
        "utf8_bytes": all_bytes,
        "target_tokens": sum(item["target_tokens"] for item in totals.values()),
        "blocks": sum(item["blocks"] for item in totals.values()),
        "bits_per_byte": all_nll / (math.log(2.0) * all_bytes) if all_bytes else None,
    }
    return result


def _worker(args) -> int:
    from adgi.native_pretrain import main as native_pretrain_main

    checkpoint = Path(args.output)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "--data", args.data,
        "--output", str(checkpoint),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--max-seq-len", str(args.max_seq_len),
        "--validation-fraction", str(args.validation_fraction),
        "--seed", str(args.seed),
        "--learning-rate", str(args.learning_rate),
        "--warmup-steps", str(args.warmup_steps),
        "--d-model", "128",
        "--layers", "12",
        "--heads", "4",
        "--kv-heads", "2",
        "--d-ff", "352",
        "--tokenizer-vocab-size", str(args.worker_vocab_size),
        "--tokenizer-sample-bytes", str(args.sample_bytes),
        "--tokenizer-sample-seed", str(args.seed),
        "--language-sampling", "none",
        "--device", "cpu",
    ]
    captured = StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(captured):
        native_pretrain_main(argv)
    training_seconds = time.perf_counter() - started
    report = json.loads(captured.getvalue())
    if report.get("status") != "training_completed":
        raise RuntimeError(f"training did not complete: {report.get('status')}")
    bpb = _evaluate_bpb(
        checkpoint, args.data, seed=args.seed,
        validation_fraction=args.validation_fraction,
        max_seq_len=args.max_seq_len,
    )
    documents = load_text_documents(args.data)
    train_documents, validation_documents = split_text_documents(
        documents, validation_fraction=args.validation_fraction, seed=args.seed
    )
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; normalize explicitly for the Ubuntu Actions runner.
    result = {
        "vocab_size": args.worker_vocab_size,
        "checkpoint": str(checkpoint),
        "training_seconds": training_seconds,
        "max_rss_kib": int(max_rss),
        "parameter_count": report["parameter_count"],
        "global_step": report["global_step"],
        "completed_epochs": report["completed_epochs"],
        "train_target_tokens": sum(
            int(item.get("target_token_count", 0)) for item in report["history"]
        ),
        "train_document_count": len(train_documents),
        "train_utf8_bytes": sum(len(item.text.encode("utf-8")) for item in train_documents),
        "validation_document_count": len(validation_documents),
        "validation_utf8_bytes": sum(len(item.text.encode("utf-8")) for item in validation_documents),
        "train_loss_by_epoch": [
            {"epoch": item["epoch"], "loss": item["train_loss"]}
            for item in report["history"]
        ],
        "native_validation_token_loss_by_block_bucket": report["validation_by_language"],
        "validation_content_token_loss_by_document_language": {
            key: value["mean_nll_nats_per_content_token"]
            for key, value in bpb.items() if key != "all"
        },
        "validation_bits_per_byte": bpb,
        "tokenizer_sampling": report["tokenizer_sampling"],
        "corpus": report["corpus"],
        "model_config": report["model_config"],
        "optimizer_state_restored": report["optimizer_state_restored"],
        "rng_state_restored": report["rng_state_restored"],
        "data_source_state_restored": report["data_source_state_restored"],
        "fresh_initialization": args.resume is None,
    }
    Path(args.result).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "vocab_size": args.worker_vocab_size,
        "training_seconds": training_seconds,
        "global_step": report["global_step"],
        "validation_bits_per_byte": bpb,
        "max_rss_kib": int(max_rss),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-sizes", default="1024,2048,4096")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--sample-bytes", type=int, default=200000)
    parser.add_argument("--worker-vocab-size", type=int)
    parser.add_argument("--output")
    parser.add_argument("--result")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.worker_vocab_size is not None:
        if not args.output or not args.result:
            parser.error("worker mode requires --output and --result")
        return _worker(args)

    vocab_sizes = [int(value) for value in args.vocab_sizes.split(",") if value.strip()]
    if len(vocab_sizes) != len(set(vocab_sizes)) or not vocab_sizes:
        parser.error("vocab-sizes must contain unique integer sizes")
    if any(value not in (1024, 2048, 4096) for value in vocab_sizes):
        parser.error("screening currently permits only 1024, 2048, and 4096")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = []
    for vocab_size in vocab_sizes:
        checkpoint = output_dir / f"native-12l-vocab-{vocab_size}.pt"
        result_path = output_dir / f"vocab-{vocab_size}-result.json"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--data", args.data,
            "--output-dir", str(output_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--max-seq-len", str(args.max_seq_len),
            "--validation-fraction", str(args.validation_fraction),
            "--seed", str(args.seed),
            "--learning-rate", str(args.learning_rate),
            "--warmup-steps", str(args.warmup_steps),
            "--sample-bytes", str(args.sample_bytes),
            "--worker-vocab-size", str(vocab_size),
            "--output", str(checkpoint),
            "--result", str(result_path),
        ]
        subprocess.run(command, check=True, cwd=ROOT)
        results.append(json.loads(result_path.read_text(encoding="utf-8")))

    if results:
        # Tokenizer-dependent fields (vocab_size, block counts, token counts)
        # are expected to differ. Compare only corpus/split/loader invariants.
        invariant_keys = (
            "corpus_fingerprint", "document_count", "train_document_count",
            "validation_document_count", "max_seq_len", "seed",
            "validation_fraction", "language_sampling",
            "cognitive_context_enabled", "max_context_tokens",
        )
        reference_corpus = results[0]["corpus"]
        reference_sampling = results[0]["tokenizer_sampling"]
        for item in results[1:]:
            if any(item["corpus"].get(key) != reference_corpus.get(key) for key in invariant_keys):
                raise RuntimeError("corpus content or split invariants changed between vocabulary runs")
            if item["tokenizer_sampling"] != reference_sampling:
                raise RuntimeError("tokenizer-fit sample changed between vocabulary runs")
    summary = {
        "status": "screening_completed",
        "experiment": "native_12l_from_scratch_tokenizer_vocabulary_ablation",
        "training_budget": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_seq_len": args.max_seq_len,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "seed": args.seed,
            "tokenizer_sample_bytes": args.sample_bytes,
            "budget_interpretation": "uniform shuffled traversal of every training block once per epoch; raw train documents/bytes are identical, while token counts and optimizer steps vary with tokenizer segmentation",
        },
        "total_wall_seconds": time.perf_counter() - started,
        "runs": results,
    }
    report_path = output_dir / "tokenizer-model-ablation-report.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(report_path), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
