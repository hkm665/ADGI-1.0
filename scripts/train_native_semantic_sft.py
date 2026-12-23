#!/usr/bin/env python3
"""Train ADGI's native Transformer on grouped semantic-frame instruction data."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adgi.native_sft_data import (
    SemanticSFTDataset,
    collate_semantic_sft,
    load_semantic_sft_jsonl,
    split_semantic_sft_examples,
)
from adgi.native_training import (
    CHECKPOINT_SCHEMA, NativeTrainingConfig, load_native_checkpoint,
    save_native_checkpoint, train_native_transformer,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_semantic_prompt import (
    SEMANTIC_FRAME_PROMPT_V2,
    build_semantic_frame_prompt,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Validated semantic-frame JSONL")
    parser.add_argument("--pretrained", help="optional BPE/byte native pretraining checkpoint")
    parser.add_argument("--output", required=True, help="Output checkpoint path")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-seq-len", type=int, help="sequence length; defaults to checkpoint context or 768 for scratch training")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=2048)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=704)
    return parser.parse_args()


def seed_training_rng(seed: int) -> None:
    """Seed model initialization and Python-side training randomness."""
    torch.manual_seed(seed)
    random.seed(seed)


def main():
    args = parse_args()
    seed_training_rng(args.seed)
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.max_seq_len is not None and args.max_seq_len < 16:
        raise SystemExit("--max-seq-len must be at least 16")
    data_path = Path(args.data)
    raw_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    examples = load_semantic_sft_jsonl(data_path)
    train_examples, validation_examples = split_semantic_sft_examples(
        examples,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    if args.pretrained:
        payload = torch.load(args.pretrained, map_location=args.device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("pretrained checkpoint has an unsupported schema")
        tokenizer_metadata = payload.get("tokenizer_metadata") or {}
        tokenizer_name = tokenizer_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
        elif tokenizer_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("pretrained checkpoint has unsupported tokenizer metadata")
        model_config = NativeTransformerConfig(**payload["model_config"])
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError("pretrained checkpoint model/tokenizer vocabulary mismatch")
        if args.max_seq_len is not None and args.max_seq_len > model_config.max_seq_len:
            raise ValueError("--max-seq-len cannot exceed pretrained model context")
        effective_seq_len = args.max_seq_len if args.max_seq_len is not None else model_config.max_seq_len
        model = build_model(model_config)
        load_native_checkpoint(args.pretrained, model, map_location=args.device)
        initialization_mode = "pretrained_checkpoint"
    else:
        tokenizer_corpus = []
        for item in train_examples:
            tokenizer_corpus.extend([
                build_semantic_frame_prompt(
                    item.text, item.context, version=SEMANTIC_FRAME_PROMPT_V2
                ),
                json.dumps(
                    dict(item.target), ensure_ascii=False,
                    separators=(",", ":"), allow_nan=False,
                ),
            ])
        tokenizer = ByteBPETokenizer.train(
            tokenizer_corpus,
            vocab_size=args.tokenizer_vocab_size,
        )
        # Size scratch checkpoints to the longest encoded supervised example
        # when the caller does not pin a context length. This avoids silently
        # excluding valid long Chinese examples from the generated training corpus.
        requested_seq_len = args.max_seq_len if args.max_seq_len is not None else 768
        if args.max_seq_len is None:
            longest_example = max(
                len(tokenizer.encode(build_semantic_frame_prompt(
                    item.text, item.context, version=SEMANTIC_FRAME_PROMPT_V2
                ), add_bos=True))
                + len(tokenizer.encode(json.dumps(
                    dict(item.target), ensure_ascii=False,
                    separators=(",", ":"), allow_nan=False,
                ), add_bos=False, add_eos=True))
                for item in examples
            )
            requested_seq_len = max(requested_seq_len, longest_example)
        model_config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.ffn_dim,
            max_seq_len=requested_seq_len,
        )
        model = build_model(model_config)
        effective_seq_len = model_config.max_seq_len
        initialization_mode = "random_from_scratch"
    train_dataset = SemanticSFTDataset(
        train_examples, tokenizer=tokenizer, max_seq_len=effective_seq_len
    )
    validation_dataset = SemanticSFTDataset(
        validation_examples, tokenizer=tokenizer, max_seq_len=effective_seq_len
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_semantic_sft,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_semantic_sft,
    )
    tokenizer_metadata = (
        tokenizer.to_metadata()
        if hasattr(tokenizer, "to_metadata")
        else {
            "kind": "byte-utf8-v1",
            "vocab_size": tokenizer.vocab_size,
            "pad": tokenizer.PAD,
            "bos": tokenizer.BOS,
            "eos": tokenizer.EOS,
            "unk": tokenizer.UNK,
        }
    )
    pretrained_digest = (
        hashlib.sha256(Path(args.pretrained).read_bytes()).hexdigest()
        if args.pretrained else None
    )
    metadata = {
        **tokenizer_metadata,
        "objective": "semantic-frame-instruction-sft",
        "pretrained_checkpoint_sha256": pretrained_digest,
        "dataset_sha256": raw_digest,
        "example_count": len(examples),
        "train_example_ids": [item.example_id for item in train_examples],
        "validation_example_ids": [item.example_id for item in validation_examples],
        "train_group_ids": sorted({item.group_id for item in train_examples}),
        "validation_group_ids": sorted({item.group_id for item in validation_examples}),
        "validation_fraction": args.validation_fraction,
        "split_seed": args.seed,
        "max_seq_len": effective_seq_len,
        "target_loss_scope": "semantic-frame-completion-only",
        "prompt_contract_version": SEMANTIC_FRAME_PROMPT_V2,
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
        tokenizer_metadata=metadata,
        device=args.device,
    )
    output_path = Path(args.output)
    checkpoint_saved_by_epoch_trainer = output_path.is_file()
    if not checkpoint_saved_by_epoch_trainer:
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
            tokenizer_metadata=metadata,
        )
    report = {
        "checkpoint": str(output_path),
        "checkpoint_saved": output_path.is_file(),
        "checkpoint_saved_by_epoch_trainer": checkpoint_saved_by_epoch_trainer,
        "partial_epoch_checkpoint": bool(result["stopped_at_max_steps"]),
        "resume_supported": checkpoint_saved_by_epoch_trainer,
        "training_status": "stopped_at_max_steps" if result["stopped_at_max_steps"] else "completed",
        "dataset_sha256": raw_digest,
        "example_count": len(examples),
        "train_count": len(train_examples),
        "validation_count": len(validation_examples),
        "training": [
            {
                "epoch": row["epoch"],
                "train_loss": row["train_loss"],
                "validation_loss": row["validation"]["loss"],
                "global_step": row["global_step"],
            }
            for row in result["history"]
        ],
        "initialization_mode": initialization_mode,
        "prompt_contract_version": SEMANTIC_FRAME_PROMPT_V2,
        "pretrained_checkpoint_sha256": pretrained_digest,
        "warning": (
            "Random initialization is only a pipeline smoke path; prefer --pretrained from a broad licensed Chinese corpus. "
            "SFT loss reduction is not proof of semantic understanding. Run untouched compositional holdouts before serving."
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
