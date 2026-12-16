#!/usr/bin/env python3
"""Train Native Transformer retrieval planning from reviewed, licensed JSONL labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# Direct script execution places ./scripts, not the repository root, on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from adgi.native_retrieval import build_retrieval_plan_dataloaders
from adgi.native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    evaluate_native_transformer,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_transformer,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Reviewed retrieval-plan JSONL")
    parser.add_argument("--pretrained", required=True, help="Existing Native Transformer checkpoint")
    parser.add_argument("--output", required=True, help="Output retrieval-SFT checkpoint")
    parser.add_argument("--report", help="JSON report path; defaults to OUTPUT.retrieval-report.json")
    parser.add_argument("--authorize-reviewed-data", action="store_true",
                        help="Explicitly authorize training on the reviewed/licensed dataset")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.authorize_reviewed_data:
        raise SystemExit("refusing to train without --authorize-reviewed-data")
    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("--epochs and --batch-size must be positive")
    data_path = Path(args.data)
    checkpoint_path = Path(args.pretrained)
    if not data_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("both --data and --pretrained must name existing files")
    output_path = Path(args.output)
    report_path = Path(args.report) if args.report else Path(str(output_path) + ".retrieval-report.json")
    protected_paths = {data_path.resolve(), checkpoint_path.resolve()}
    if output_path.resolve() in protected_paths:
        raise ValueError("--output must not overwrite the source dataset or pretrained checkpoint")
    if report_path.resolve() in protected_paths or report_path.resolve() == output_path.resolve():
        raise ValueError("--report must not overwrite the dataset, source checkpoint or output checkpoint")
    raw_lines = [line for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = [json.loads(line) for line in raw_lines]
    payload = torch.load(checkpoint_path, map_location=args.device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("pretrained checkpoint has an unsupported schema")
    tokenizer_metadata = dict(payload.get("tokenizer_metadata") or {})
    if tokenizer_metadata.get("tokenizer") == ByteBPETokenizer.tokenizer_id:
        tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
    elif tokenizer_metadata.get("kind") == "byte-utf8-v1":
        tokenizer = ByteTokenizer()
    else:
        raise ValueError("pretrained checkpoint is missing supported tokenizer metadata")
    config = NativeTransformerConfig(**payload["model_config"])
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("checkpoint model/tokenizer vocabulary mismatch")
    max_seq_len = args.max_seq_len or config.max_seq_len
    if max_seq_len > config.max_seq_len or max_seq_len < 32:
        raise ValueError("--max-seq-len must be between 32 and checkpoint max_seq_len")

    train_loader, validation_loader, sealed_test_loader, manifest = build_retrieval_plan_dataloaders(
        examples,
        batch_size=args.batch_size,
        max_seq_len=max_seq_len,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        authorize_training=True,
    )
    model = build_model(config)
    load_native_checkpoint(checkpoint_path, model, map_location=args.device)
    checkpoint_metadata = dict(tokenizer_metadata)
    checkpoint_metadata["retrieval_sft"] = {
        "schema": manifest["schema"],
        "prompt_version": manifest["prompt_version"],
        "corpus_fingerprint": manifest["corpus_fingerprint"],
        "seed": manifest["seed"],
        "train_count": manifest["train_count"],
        "validation_count": manifest["validation_count"],
        "sealed_test_count": manifest["sealed_test_count"],
        "training_authorized_by_caller": True,
    }
    training_config = NativeTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    result = train_native_transformer(
        model,
        train_loader,
        config=training_config,
        validation_batches=validation_loader,
        checkpoint_path=args.output,
        tokenizer_metadata=checkpoint_metadata,
        device=args.device,
    )
    sealed = evaluate_native_transformer(result["model"], sealed_test_loader, device=args.device)
    checkpoint_saved_by_epoch_trainer = output_path.is_file()
    if not checkpoint_saved_by_epoch_trainer:
        # max_steps may stop inside an epoch. Preserve the trained weights as
        # an explicitly partial snapshot; completed_epochs remains unchanged,
        # so resume restarts the incomplete epoch instead of skipping it.
        save_native_checkpoint(
            output_path,
            result["model"],
            optimizer=None,
            training_state={
                "completed_epochs": result["completed_epochs"],
                "global_step": result["global_step"],
                "history": result["history"],
                "training_config": {
                    "epochs": training_config.epochs,
                    "learning_rate": training_config.learning_rate,
                    "weight_decay": training_config.weight_decay,
                    "grad_clip_norm": training_config.grad_clip_norm,
                    "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
                    "max_steps": training_config.max_steps,
                    "seed": training_config.seed,
                    "cognitive_state_mode": training_config.cognitive_state_mode,
                },
                "partial_epoch": bool(result["stopped_at_max_steps"]),
                "checkpoint_kind": "partial_inference_snapshot",
                "resume_supported": False,
                "resume_policy": "inference_only",
            },
            tokenizer_metadata=checkpoint_metadata,
        )
    checkpoint_sha = hashlib.sha256(output_path.read_bytes()).hexdigest()
    report = {
        "schema": "adgi-native-retrieval-sft-report-v1",
        "checkpoint": str(output_path),
        "checkpoint_sha256": checkpoint_sha,
        "source_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "manifest": manifest,
        "training": {
            "global_step": result["global_step"],
            "history": result["history"],
            "status": "stopped_at_max_steps" if result["stopped_at_max_steps"] else "completed",
            "partial_epoch_checkpoint": bool(result["stopped_at_max_steps"]),
            "resume_supported": checkpoint_saved_by_epoch_trainer,
            "checkpoint_saved_by_epoch_trainer": checkpoint_saved_by_epoch_trainer,
        },
        "sealed_test": sealed,
        "capability_claim": "training_run_completed; retrieval_planning_quality_not_established_without_task_metrics",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(output_path),
        "checkpoint_sha256": checkpoint_sha,
        "report": str(report_path),
        "global_step": result["global_step"],
        "sealed_test_loss": sealed["loss"],
        "sealed_test_batches": sealed["batch_count"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
