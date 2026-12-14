"""Command-line entry point for small-scale ADGI-native text pretraining."""
from __future__ import annotations

import argparse
import json
import random

from .native_data import build_text_dataloaders
from .native_training import NativeTrainingConfig, train_native_transformer
from .native_transformer import NativeTransformerConfig, build_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt/.md files or JSONL corpus directory/file")
    parser.add_argument("--output", required=True, help="checkpoint destination")
    parser.add_argument("--resume", help="resume from an ADGI checkpoint")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true", help="train with JSONL context items in the six ADGI channels")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    tokenizer_config = {"kind": "byte-utf8-v1", "vocab_size": 260, "pad": 0, "bos": 1, "eos": 2, "unk": 3}
    train_loader, validation_loader, manifest = build_text_dataloaders(
        args.data,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len + (args.max_context_tokens if args.use_cognitive_context else 0),
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        include_cognitive_context=args.use_cognitive_context,
        max_context_tokens=args.max_context_tokens if args.use_cognitive_context else 0,
    )
    model_config = NativeTransformerConfig(
        vocab_size=260,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
    )
    model = build_model(model_config)
    result = train_native_transformer(
        model,
        train_loader,
        config=NativeTrainingConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_steps=args.max_steps,
            seed=args.seed,
        ),
        validation_batches=validation_loader,
        checkpoint_path=args.output,
        resume_from=args.resume,
        tokenizer_metadata={**tokenizer_config, "corpus": manifest},
        device=args.device,
    )
    report = {
        "status": "training_completed",
        "checkpoint": args.output,
        "global_step": result["global_step"],
        "history": result["history"],
        "corpus": manifest,
        "model_config": model_config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
