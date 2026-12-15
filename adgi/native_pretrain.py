"""Command-line entry point for ADGI-native text pretraining."""
from __future__ import annotations

import argparse
import json
import random

import torch

from .native_data import (
    build_text_dataloaders,
    load_text_documents,
    split_text_documents,
)
from .native_tokenizer import ByteBPETokenizer
from .native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    train_native_transformer,
)
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt/.md files or JSONL corpus directory/file")
    parser.add_argument("--output", required=True, help="checkpoint destination")
    parser.add_argument("--resume", help="resume from an ADGI checkpoint with identical corpus/tokenizer metadata")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    context_group = parser.add_mutually_exclusive_group()
    context_group.add_argument("--use-cognitive-context", dest="use_cognitive_context", action="store_true")
    context_group.add_argument("--no-use-cognitive-context", dest="use_cognitive_context", action="store_false")
    parser.set_defaults(use_cognitive_context=None)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--kv-heads", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)

    # MoE is an opt-in FFN replacement. Omitting these flags preserves the dense baseline.
    parser.add_argument("--ffn-type", choices=("swiglu", "moe"), default=None,
                        help="feed-forward architecture; defaults to dense SwiGLU for new runs")
    parser.add_argument("--moe-num-experts", type=int, default=None)
    parser.add_argument("--moe-top-k", type=int, default=None)
    parser.add_argument("--moe-aux-loss-coefficient", type=float, default=None)
    parser.add_argument("--moe-max-routed-tokens", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    return parser



def _resolve_data_config(args, resume_payload=None):
    """Resolve data-shape flags from a checkpoint unless explicitly overridden."""
    saved_corpus = {}
    if resume_payload is not None:
        metadata = resume_payload.get("tokenizer_metadata") or {}
        saved_corpus = metadata.get("corpus") or {}
        if not isinstance(saved_corpus, dict):
            raise ValueError("resume checkpoint corpus metadata must be an object")
    explicit_context_budget = args.max_context_tokens is not None
    defaults = {
        "max_seq_len": 768,
        "max_context_tokens": 256,
        "use_cognitive_context": False,
    }
    saved_names = {
        "max_seq_len": "max_seq_len",
        "max_context_tokens": "max_context_tokens",
        "use_cognitive_context": "cognitive_context_enabled",
    }
    for name, default in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, saved_corpus.get(saved_names[name], default))
    if args.max_seq_len <= 0 or args.max_context_tokens < 0:
        raise ValueError("sequence and context token limits must be positive/non-negative")
    if explicit_context_budget and not args.use_cognitive_context and args.max_context_tokens > 0:
        raise ValueError("--max-context-tokens requires cognitive context to be enabled")
    return args


def _build_model_config(args, tokenizer, resume_payload=None):
    """Build a dense/MoE config and reject explicit architecture drift on resume."""
    if resume_payload is not None:
        raw_config = resume_payload.get("model_config")
        if not isinstance(raw_config, dict):
            raise ValueError("resume checkpoint model_config must be an object")
        model_config = NativeTransformerConfig(**raw_config)
        model_config.validate()
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError("resume checkpoint model vocabulary does not match tokenizer")
        moe_options = (
            args.moe_num_experts, args.moe_top_k,
            args.moe_aux_loss_coefficient, args.moe_max_routed_tokens,
        )
        if any(value is not None for value in moe_options) and model_config.ffn_type != "moe":
            raise ValueError("MoE-specific options require a checkpoint with ffn_type='moe'")
        explicit = (
            ("d_model", "d_model"),
            ("layers", "n_layers"),
            ("heads", "n_heads"),
            ("kv_heads", "n_kv_heads"),
            ("d_ff", "d_ff"),
            ("ffn_type", "ffn_type"),
            ("moe_num_experts", "moe_num_experts"),
            ("moe_top_k", "moe_top_k"),
            ("moe_aux_loss_coefficient", "moe_aux_loss_coefficient"),
            ("moe_max_routed_tokens", "moe_max_routed_tokens"),
        )
        for argument, field_name in explicit:
            requested = getattr(args, argument, None)
            if requested is not None and requested != getattr(model_config, field_name):
                raise ValueError(
                    f"resume checkpoint {field_name} does not match explicit --{argument}"
                )
        return model_config

    moe_options = (
        args.moe_num_experts, args.moe_top_k,
        args.moe_aux_loss_coefficient, args.moe_max_routed_tokens,
    )
    if any(value is not None for value in moe_options) and args.ffn_type != "moe":
        raise ValueError("MoE-specific options require --ffn-type moe")
    effective_max_seq_len = 768 if args.max_seq_len is None else args.max_seq_len
    effective_context_tokens = (
        256 if args.max_context_tokens is None else args.max_context_tokens
    )
    model_config = NativeTransformerConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=(128 if args.d_model is None else args.d_model),
        n_layers=(4 if args.layers is None else args.layers),
        n_heads=(4 if args.heads is None else args.heads),
        n_kv_heads=(2 if args.kv_heads is None else args.kv_heads),
        d_ff=(352 if args.d_ff is None else args.d_ff),
        max_seq_len=(768 if args.max_seq_len is None else args.max_seq_len) + (
            args.max_context_tokens if args.use_cognitive_context else 0
        ),
        ffn_type=args.ffn_type or "swiglu",
        moe_num_experts=4 if args.moe_num_experts is None else args.moe_num_experts,
        moe_top_k=2 if args.moe_top_k is None else args.moe_top_k,
        moe_aux_loss_coefficient=(
            0.01 if args.moe_aux_loss_coefficient is None
            else args.moe_aux_loss_coefficient
        ),
        moe_max_routed_tokens=(
            16384 if args.moe_max_routed_tokens is None
            else args.moe_max_routed_tokens
        ),
    )
    model_config.validate()
    return model_config


def _build_tokenizer_corpus(
    documents, *, include_context: bool, max_bytes: int, seed: int = 17
):
    """Build a deterministic document-stratified BPE sample within a UTF-8 byte budget."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be a positive integer")

    groups = []
    for document in documents:
        pieces = [document.text]
        if include_context:
            pieces.extend(item.text for item in document.context)
        text = "\\n".join(value for value in pieces if isinstance(value, str) and value)
        if text:
            groups.append(text)
    if not groups:
        raise ValueError("training partition contains no tokenizer training text")

    rng = random.Random(seed)
    rng.shuffle(groups)
    # A four-byte floor permits at least one Unicode code point per selected
    # document in the worst case; tiny budgets still sample one ASCII document.
    sample_count = min(len(groups), max(1, max_bytes // 4))
    selected = groups[:sample_count]
    base_quota, remainder = divmod(max_bytes, sample_count)
    samples = []
    for index, candidate in enumerate(selected):
        quota = base_quota + (1 if index < remainder else 0)
        characters = list(candidate)
        widths = [len(character.encode("utf-8")) for character in characters]
        total_bytes = sum(widths)
        if not total_bytes:
            continue

        # Pick only a start position with enough remaining UTF-8 bytes to fill
        # the quota when the source is longer than the quota. This avoids
        # wasting most of the budget on a short random suffix.
        if total_bytes <= quota:
            samples.append(candidate)
            continue
        required = quota
        starts = []
        remaining = total_bytes
        for position, width in enumerate(widths):
            if width <= quota and remaining >= required:
                starts.append(position)
            remaining -= width
        if not starts:
            # A quota smaller than every code point (e.g. one byte for a
            # Chinese-only document) cannot yield a valid UTF-8 sample.
            continue
        start = rng.choice(starts)
        window = []
        used = 0
        for character, width in zip(characters[start:], widths[start:]):
            if used + width > quota:
                break
            window.append(character)
            used += width
        if window:
            samples.append("".join(window))

    if not samples:
        raise ValueError("tokenizer byte budget is too small for available UTF-8 training text")
    return samples


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    documents = load_text_documents(args.data)
    train_documents, _ = split_text_documents(
        documents,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    resume_payload = None
    if args.resume:
        resume_payload = torch.load(args.resume, map_location=args.device, weights_only=True)
        if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("resume checkpoint has an unsupported schema")
        saved_metadata = resume_payload.get("tokenizer_metadata") or {}
        tokenizer_name = saved_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(saved_metadata)
        elif saved_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("resume checkpoint has unsupported tokenizer metadata")
    args = _resolve_data_config(args, resume_payload)
    if resume_payload is None:
        samples = _build_tokenizer_corpus(
            train_documents,
            include_context=args.use_cognitive_context,
            max_bytes=args.tokenizer_sample_bytes,
            seed=args.seed,
        )
        tokenizer = ByteBPETokenizer.train(
            samples,
            vocab_size=args.tokenizer_vocab_size,
        )
    train_loader, validation_loader, manifest = build_text_dataloaders(
        args.data,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        include_cognitive_context=args.use_cognitive_context,
        max_context_tokens=args.max_context_tokens if args.use_cognitive_context else 0,
    )
    if resume_payload is not None:
        tokenizer_metadata = resume_payload.get("tokenizer_metadata") or {}
        if tokenizer_metadata.get("corpus") != manifest:
            raise ValueError("resume corpus/split/context manifest does not match checkpoint")
        model_config = _build_model_config(args, tokenizer, resume_payload)
        if model_config.max_seq_len != args.max_seq_len + (
            args.max_context_tokens if args.use_cognitive_context else 0
        ):
            raise ValueError("resume sequence/context configuration does not match checkpoint")
    else:
        tokenizer_metadata = {
            **tokenizer.to_metadata(),
            "corpus": manifest,
        }
        model_config = _build_model_config(args, tokenizer)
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
        tokenizer_metadata=tokenizer_metadata,
        device=args.device,
    )
    report = {
        "status": "training_completed",
        "checkpoint": args.output,
        "global_step": result["global_step"],
        "history": result["history"],
        "corpus": manifest,
        "tokenizer": tokenizer.to_metadata(),
        "model_config": model_config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "warning": "Pretraining loss is not evidence of semantic understanding; use the live Chinese holdout benchmark.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
