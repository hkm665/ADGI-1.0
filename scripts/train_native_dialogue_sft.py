#!/usr/bin/env python3
"""Fine-tune an ADGI checkpoint on multi-turn assistant response targets."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adgi.native_dialogue_sft_data import (
    DialogueSFTDataset, collate_dialogue_sft, load_dialogue_jsonl,
)
from adgi.native_training import (
    NativeTrainingConfig, load_native_checkpoint, train_native_transformer,
)
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_base_checkpoint(path, device, requested_seq_len):
    """Restore model weights and the exact tokenizer from an ADGI checkpoint."""
    checkpoint_sha256 = sha(path)
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("base checkpoint is missing model_config")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(path, model, map_location=device)
    # The config read above and the weights read by load_native_checkpoint are
    # separate file operations. Refuse a moving/replaced checkpoint so the
    # recorded parent digest always identifies the weights actually restored.
    if sha(path) != checkpoint_sha256:
        raise ValueError("base checkpoint changed while it was being loaded")
    tokenizer_metadata = restored.get("tokenizer_metadata") or {}
    tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("base checkpoint tokenizer/model vocabulary mismatch")
    if requested_seq_len > config.max_seq_len:
        raise ValueError(
            f"requested max_seq_len={requested_seq_len} exceeds base checkpoint limit={config.max_seq_len}"
        )
    return model, config, tokenizer, tokenizer_metadata, checkpoint_sha256


def select(rows, limit, seed):
    """Select a deterministic bilingual sample without splitting conversation trees."""
    groups = {lang: [row for row in rows if row.language == lang] for lang in ("zh", "en")}
    if not groups["zh"] or not groups["en"]:
        raise ValueError("bilingual dialogue training requires both zh and en examples in each split")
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
            key=lambda row: hashlib.sha256(
                f"{seed}\\0{lang}\\0{row.example_id}".encode()
            ).digest(),
        )
        selected.extend(ranked[:min(quota[lang], len(ranked))])
    return sorted(selected, key=lambda row: (row.language, row.example_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train-jsonl", "validation-jsonl", "output", "report"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--base-checkpoint", help="ADGI native pretraining checkpoint to fine-tune")
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=1408)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if (args.layers <= 0 or args.batch_size <= 0 or args.max_seq_len < 32
            or args.tokenizer_vocab_size < 260 or args.epochs <= 0):
        parser.error("invalid model/training dimensions")

    train_path, validation_path = Path(args.train_jsonl), Path(args.validation_jsonl)
    train_rows = load_dialogue_jsonl(train_path)
    validation_rows = load_dialogue_jsonl(validation_path)
    train_tree_ids = {row.tree_id for row in train_rows}
    validation_tree_ids = {row.tree_id for row in validation_rows}
    if train_tree_ids & validation_tree_ids:
        raise SystemExit("conversation-tree leakage detected")

    train_rows = select(train_rows, args.max_train_examples, args.seed)
    validation_rows = select(validation_rows, args.max_validation_examples, args.seed + 1)

    base_checkpoint_sha256 = None
    if args.base_checkpoint:
        model, config, tokenizer, tokenizer_metadata, base_checkpoint_sha256 = (
            load_base_checkpoint(args.base_checkpoint, args.device, args.max_seq_len)
        )
        sequence_length = args.max_seq_len
        initialization = "pretrained_adgi_checkpoint"
        tokenizer_training_scope = "reused_exact_base_checkpoint_tokenizer"
    else:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        tokenizer_corpus = [text for example in train_rows for _role, text in example.turns]
        tokenizer = ByteBPETokenizer.train(
            tokenizer_corpus, vocab_size=args.tokenizer_vocab_size
        )
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.ffn_dim,
            max_seq_len=args.max_seq_len,
        )
        model = build_model(config)
        tokenizer_metadata = tokenizer.to_metadata()
        sequence_length = args.max_seq_len
        initialization = "random_from_scratch"
        tokenizer_training_scope = "selected_training_conversations_only"

    # A base checkpoint restores its saved RNG state; reset to the requested
    # fine-tuning seed so this run has its own deterministic stochastic stream.
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_dataset = DialogueSFTDataset(
        train_rows, tokenizer=tokenizer, max_seq_len=sequence_length
    )
    validation_dataset = DialogueSFTDataset(
        validation_rows, tokenizer=tokenizer, max_seq_len=sequence_length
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
        epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed
    )
    metadata = {
        **tokenizer_metadata,
        "objective": "multi-turn-natural-language-dialogue-sft",
        "initialization": initialization,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "train_jsonl_sha256": sha(train_path),
        "validation_jsonl_sha256": sha(validation_path),
        "train_tree_ids_sha256": hashlib.sha256(
            "\n".join(sorted(train_tree_ids)).encode()
        ).hexdigest(),
        "validation_tree_ids_sha256": hashlib.sha256(
            "\n".join(sorted(validation_tree_ids)).encode()
        ).hexdigest(),
        "train_example_count": len(train_rows),
        "validation_example_count": len(validation_rows),
        "target_loss_scope": "assistant-response-tokens-only",
        "context_truncation_policy": "drop-oldest-whole-turns; keep newest turns",
        "context_truncation_policy_version": "1",
        "max_seq_len": sequence_length,
        "tokenizer_training_scope": tokenizer_training_scope,
    }

    result = train_native_transformer(
        model, train_loader, config=training_config,
        validation_batches=validation_loader, checkpoint_path=args.output,
        tokenizer_metadata=metadata, device=args.device,
    )
    checkpoint_sha256 = sha(args.output)
    report = {
        "schema": "adgi-native-dialogue-sft-training-report-v2",
        "status": "completed" if not result["stopped_at_max_steps"] else "stopped_at_max_steps",
        "scope": "dialogue fine-tuning; not production conversation-quality qualification",
        "initialization": initialization,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "model_config": config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "tokenizer": tokenizer.to_metadata(),
        "tokenizer_training_scope": tokenizer_training_scope,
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
        "train_jsonl_sha256": metadata["train_jsonl_sha256"],
        "validation_jsonl_sha256": metadata["validation_jsonl_sha256"],
        "history": result["history"],
        "global_step": result["global_step"],
        "checkpoint": str(Path(args.output)),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_resume_supported": True,
        "limitations": [
            "Dialogue fine-tuning quality depends on the quality and scale of the base pretraining checkpoint.",
            "A limited bilingual dialogue evaluation does not qualify broad general-purpose conversation ability.",
            "Held-out loss is not a substitute for generated-response human evaluation.",
        ],
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"],
        "global_step": report["global_step"],
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "initialization": initialization,
        "checkpoint_sha256": checkpoint_sha256,
        "history": result["history"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
