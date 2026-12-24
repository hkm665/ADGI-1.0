#!/usr/bin/env python3
"""Train ADGI Native Transformer on multi-turn assistant response targets."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adgi.native_dialogue_sft_checkpoint import (
    build_dialogue_sft_checkpoint_metadata,
    load_dialogue_sft_base_checkpoint,
)
from adgi.native_dialogue_sft_data import (
    DialogueSFTDataset,
    collate_dialogue_sft,
    load_dialogue_jsonl,
)
from adgi.native_fingerprints import build_base_fingerprint_manifest
from adgi.native_training import NativeTrainingConfig, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(rows, limit, seed):
    groups = {lang: [x for x in rows if x.language == lang] for lang in ("zh", "en")}
    if not groups["zh"] or not groups["en"]:
        raise ValueError("bilingual dialogue pilot requires both zh and en examples in each split")
    if limit is None:
        quota = {lang: len(items) for lang, items in groups.items()}
    else:
        if limit < 2:
            raise ValueError("bilingual sample limit must be at least two")
        quota = {"zh": limit // 2, "en": limit // 2}
        quota["zh"] += limit % 2
    selected = []
    for lang, items in groups.items():
        ranked = sorted(
            items,
            key=lambda x: hashlib.sha256(
                f"{seed}\0{lang}\0{x.example_id}".encode()
            ).digest(),
        )
        selected.extend(ranked[:min(quota[lang], len(ranked))])
    return sorted(selected, key=lambda x: (x.language, x.example_id))


def _build_random_config(args, vocab_size):
    return NativeTransformerConfig(
        vocab_size=vocab_size,
        d_model=256 if args.d_model is None else args.d_model,
        n_layers=48 if args.layers is None else args.layers,
        n_heads=8 if args.heads is None else args.heads,
        n_kv_heads=4 if args.kv_heads is None else args.kv_heads,
        d_ff=704 if args.ffn_dim is None else args.ffn_dim,
        max_seq_len=512 if args.max_seq_len is None else args.max_seq_len,
    )


def _validate_base_overrides(args, config):
    for arg_name, config_name in (
        ("layers", "n_layers"),
        ("d_model", "d_model"),
        ("heads", "n_heads"),
        ("kv_heads", "n_kv_heads"),
        ("ffn_dim", "d_ff"),
        ("max_seq_len", "max_seq_len"),
    ):
        requested = getattr(args, arg_name)
        if requested is not None and requested != getattr(config, config_name):
            raise ValueError(
                f"--{arg_name.replace('_', '-')}={requested} conflicts with "
                f"base checkpoint {config_name}={getattr(config, config_name)}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train-jsonl", "validation-jsonl", "output", "report"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument(
        "--initialization",
        choices=("random_from_scratch", "base_checkpoint"),
        required=True,
        help="Explicitly identify random initialization or frozen base-checkpoint inheritance.",
    )
    parser.add_argument("--base-checkpoint")
    parser.add_argument("--layers", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--ffn-dim", type=int)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--tokenizer-vocab-size", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.batch_size <= 0 or args.epochs <= 0:
        parser.error("--batch-size and --epochs must be positive")
    for name in ("layers", "d_model", "heads", "kv_heads", "ffn_dim"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_seq_len is not None and args.max_seq_len < 32:
        parser.error("--max-seq-len must be at least 32")
    if args.tokenizer_vocab_size is not None and args.tokenizer_vocab_size < 260:
        parser.error("--tokenizer-vocab-size must be at least 260")
    if args.initialization == "base_checkpoint" and not args.base_checkpoint:
        parser.error("--initialization base_checkpoint requires --base-checkpoint")
    if args.initialization == "random_from_scratch" and args.base_checkpoint:
        parser.error("--base-checkpoint requires --initialization base_checkpoint")

    train_path = Path(args.train_jsonl)
    validation_path = Path(args.validation_jsonl)
    train_rows = load_dialogue_jsonl(train_path)
    validation_rows = load_dialogue_jsonl(validation_path)
    train_tree_ids = {row.tree_id for row in train_rows}
    validation_tree_ids = {row.tree_id for row in validation_rows}
    if train_tree_ids & validation_tree_ids:
        raise SystemExit("conversation-tree leakage detected")

    train_rows = select(train_rows, args.max_train_examples, args.seed)
    validation_rows = select(validation_rows, args.max_validation_examples, args.seed + 1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    parent_checkpoint_sha256 = None
    base_fingerprint_manifest = None
    if args.initialization == "base_checkpoint":
        inherited = load_dialogue_sft_base_checkpoint(
            args.base_checkpoint, device=args.device,
        )
        model = inherited["model"]
        config = inherited["config"]
        tokenizer = inherited["tokenizer"]
        base_metadata = inherited["tokenizer_metadata"]
        base_fingerprint_manifest = inherited["base_fingerprint_manifest"]
        parent_checkpoint_sha256 = inherited["parent_checkpoint_sha256"]
        _validate_base_overrides(args, config)
        if (
            args.tokenizer_vocab_size is not None
            and args.tokenizer_vocab_size != tokenizer.vocab_size
        ):
            raise ValueError("--tokenizer-vocab-size conflicts with frozen base tokenizer")
        tokenizer_metadata = build_dialogue_sft_checkpoint_metadata(
            base_metadata,
            train_jsonl_sha256=sha(train_path),
            validation_jsonl_sha256=sha(validation_path),
            train_tree_ids_sha256=hashlib.sha256(
                "\n".join(sorted(train_tree_ids)).encode()
            ).hexdigest(),
            validation_tree_ids_sha256=hashlib.sha256(
                "\n".join(sorted(validation_tree_ids)).encode()
            ).hexdigest(),
        )
    else:
        tokenizer_corpus = [
            text for example in train_rows for _role, text in example.turns
        ]
        tokenizer = ByteBPETokenizer.train(
            tokenizer_corpus,
            vocab_size=args.tokenizer_vocab_size or 512,
        )
        config = _build_random_config(args, tokenizer.vocab_size)
        config.validate()
        model = build_model(config)
        tokenizer_metadata = {
            **tokenizer.to_metadata(),
            "objective": "multi-turn-natural-language-dialogue-sft",
            "train_jsonl_sha256": sha(train_path),
            "validation_jsonl_sha256": sha(validation_path),
            "train_tree_ids_sha256": hashlib.sha256(
                "\n".join(sorted(train_tree_ids)).encode()
            ).hexdigest(),
            "validation_tree_ids_sha256": hashlib.sha256(
                "\n".join(sorted(validation_tree_ids)).encode()
            ).hexdigest(),
            "initialization": "random_from_scratch",
        }

    max_seq_len = config.max_seq_len
    train_dataset = DialogueSFTDataset(
        train_rows, tokenizer=tokenizer, max_seq_len=max_seq_len,
    )
    validation_dataset = DialogueSFTDataset(
        validation_rows, tokenizer=tokenizer, max_seq_len=max_seq_len,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        generator=generator, collate_fn=collate_dialogue_sft,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_dialogue_sft,
    )
    training_config = NativeTrainingConfig(
        epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed,
    )
    result = train_native_transformer(
        model,
        train_loader,
        config=training_config,
        validation_batches=validation_loader,
        checkpoint_path=args.output,
        tokenizer_metadata=tokenizer_metadata,
        base_fingerprint_manifest=base_fingerprint_manifest,
        device=args.device,
    )
    report = {
        "schema": "adgi-native-dialogue-sft-training-report-v2",
        "status": "completed" if not result["stopped_at_max_steps"] else "stopped_at_max_steps",
        "scope": "real OASST1 dialogue pilot; not production conversation-quality qualification",
        "initialization": args.initialization,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "base_fingerprint_manifest": base_fingerprint_manifest,
        "model_config": config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "tokenizer": tokenizer.to_metadata(),
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "train_language_counts": {
            lang: sum(row.language == lang for row in train_rows) for lang in ("zh", "en")
        },
        "validation_language_counts": {
            lang: sum(row.language == lang for row in validation_rows) for lang in ("zh", "en")
        },
        "train_context_truncated": train_dataset.truncated_context_count,
        "validation_context_truncated": validation_dataset.truncated_context_count,
        "train_long_targets_dropped": train_dataset.dropped_long_target_count,
        "validation_long_targets_dropped": validation_dataset.dropped_long_target_count,
        "train_original_examples": train_dataset.original_example_count,
        "validation_original_examples": validation_dataset.original_example_count,
        "train_segmented_targets": train_dataset.segmented_target_count,
        "validation_segmented_targets": validation_dataset.segmented_target_count,
        "train_target_tokens": train_dataset.target_token_count,
        "validation_target_tokens": validation_dataset.target_token_count,
        "train_supervised_target_tokens": train_dataset.supervised_target_token_count,
        "validation_supervised_target_tokens": validation_dataset.supervised_target_token_count,
        "target_windowing_policy": "assistant-target-continuation-v1",
        "train_jsonl_sha256": sha(train_path),
        "validation_jsonl_sha256": sha(validation_path),
        "history": result["history"],
        "global_step": result["global_step"],
        "checkpoint": str(Path(args.output)),
        "checkpoint_sha256": sha(args.output),
        "checkpoint_resume_supported": True,
        "limitations": [
            "This SFT run is not evidence of acceptable dialogue quality until held-out generations pass human review.",
            "Random initialization and inherited-base initialization are reported as distinct regimes.",
        ],
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "initialization": report["initialization"],
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "global_step": report["global_step"],
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "history": result["history"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
