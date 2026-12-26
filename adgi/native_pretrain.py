"""Command-line entry point for ADGI-native text pretraining."""
# Keep the pretraining CLI as a source-level trigger for pilot workflow revisions.
from __future__ import annotations

import argparse
import json
import os
import random

import torch

from .checkpoint_store import CheckpointStore
from .native_checkpoint_store import (
    NativeCheckpointStoreWriter,
    resume_native_training_from_store,
)
from .native_data import (
    build_stateful_text_dataloaders,
    load_text_documents,
    split_text_documents,
    _language_bucket,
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
    parser.add_argument("--checkpoint-store", help="checkpoint object-store directory")
    parser.add_argument("--session-id", help="checkpoint-store training session ID")
    parser.add_argument("--lease-owner", help="unique writer identity; defaults to this process ID")
    parser.add_argument("--lease-seconds", type=float, default=3600.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", choices=("bootstrap", "adgi_48l"), default="bootstrap", help="explicit model profile; adgi_48l selects the canonical bilingual 48-layer target")
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--language-sampling", choices=("none", "token_balanced"), default="none")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="micro-batches per optimizer update")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--tokenizer-vocab-size", type=int)
    parser.add_argument("--tokenizer-sample-bytes", type=int)
    parser.add_argument("--tokenizer-sample-seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    return parser


def _build_tokenizer_corpus(
    documents, *, include_context: bool, max_bytes: int, seed: int = 17
):
    """Build a deterministic, language-stratified byte-budgeted tokenizer sample."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise TypeError("tokenizer-sample-bytes must be an integer")
    if max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("tokenizer sample seed must be an integer")
    if seed < 0:
        raise ValueError("tokenizer sample seed must be non-negative")
    if not isinstance(include_context, bool):
        raise TypeError("include_context must be bool")
    import random

    buckets = {"zh": [], "en": [], "other": []}
    for document in documents:
        candidates = [document.text]
        if include_context:
            candidates.extend(item.text for item in document.context)
        for candidate in candidates:
            if candidate:
                buckets[_language_bucket(candidate)].append(candidate)
    rng = random.Random(seed)
    for values in buckets.values():
        rng.shuffle(values)
    active = [key for key in ("zh", "en", "other") if buckets[key]]
    if not active:
        raise ValueError("training partition contains no tokenizer training text")
    # Reserve equal byte quotas for Chinese and English when both exist; any
    # unused quota is redistributed deterministically to remaining buckets.
    quotas = {key: max_bytes // len(active) for key in active}
    quotas[active[-1]] += max_bytes - sum(quotas.values())
    # Track a byte cursor for every candidate. The fill pass must continue
    # from the unconsumed suffix; restarting at byte zero silently duplicates
    # tokenizer evidence and changes BPE frequency statistics.
    offsets = {key: [0] * len(buckets[key]) for key in active}
    selected = []
    used = 0

    def take_valid_utf8(candidate: str, offset: int, budget: int):
        raw = candidate.encode("utf-8")
        end = min(len(raw), offset + budget)
        while end > offset:
            chunk = raw[offset:end]
            try:
                sample = chunk.decode("utf-8", errors="strict")
                return sample, len(chunk)
            except UnicodeDecodeError:
                end -= 1
        return "", 0

    for key in active:
        budget = quotas[key]
        for index, candidate in enumerate(buckets[key]):
            if budget <= 0:
                break
            sample, consumed = take_valid_utf8(candidate, offsets[key][index], budget)
            if consumed:
                selected.append(sample)
                offsets[key][index] += consumed
                used += consumed
                budget -= consumed

    # Redistribute unused quota without ever revisiting consumed bytes.
    if used < max_bytes:
        for key in active:
            for index, candidate in enumerate(buckets[key]):
                if used >= max_bytes:
                    break
                remaining = len(candidate.encode("utf-8")) - offsets[key][index]
                if remaining <= 0:
                    continue
                sample, consumed = take_valid_utf8(
                    candidate, offsets[key][index], max_bytes - used
                )
                if consumed:
                    selected.append(sample)
                    offsets[key][index] += consumed
                    used += consumed
            if used >= max_bytes:
                break
    if not selected:
        raise ValueError("training partition contains no tokenizer training text")
    return selected


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.checkpoint_store:
        if args.resume:
            raise ValueError("--resume and --checkpoint-store cannot be used together")
        if not args.session_id:
            raise ValueError("--checkpoint-store requires --session-id")
        store = CheckpointStore(args.checkpoint_store)
        store_head = store.get_head_metadata(args.session_id)
        lease_owner = args.lease_owner or f"native-pretrain:{os.getpid()}"
    else:
        if args.session_id or args.lease_owner:
            raise ValueError("--session-id/--lease-owner require --checkpoint-store")
        store = None
        store_head = None
        lease_owner = None

    if args.profile == "adgi_48l":
        profile_defaults = {
            "d_model": 512, "layers": 48, "heads": 8, "kv_heads": 4,
            "d_ff": 1408, "tokenizer_vocab_size": 32768,
            "max_seq_len": 4096,
        }
        if args.tokenizer_sample_bytes is None:
            raise ValueError(
                "--profile adgi_48l requires an explicit --tokenizer-sample-bytes "
                "budget; the old 200KB bootstrap sample is not an adequate default "
                "for a 32K bilingual vocabulary"
            )
    else:
        profile_defaults = {
            "d_model": 128, "layers": 12, "heads": 4, "kv_heads": 2,
            "d_ff": 352, "tokenizer_vocab_size": 512,
            "max_seq_len": 768, "tokenizer_sample_bytes": 200000,
        }
    for name, default in profile_defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    documents = load_text_documents(args.data)
    train_documents, _ = split_text_documents(
        documents,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    resume_payload = None
    store_tokenizer_metadata = None

    if store_head is not None:
        store_metadata = store_head["manifest"]["metadata"]
        store_tokenizer_metadata = store_metadata.get("tokenizer_metadata")
        if not isinstance(store_tokenizer_metadata, dict):
            raise ValueError("checkpoint-store head is missing tokenizer metadata")
        tokenizer_name = store_tokenizer_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(store_tokenizer_metadata)
        elif store_tokenizer_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("checkpoint-store head has unsupported tokenizer metadata")
        model_config_data = store_metadata.get("model_config")
        if not isinstance(model_config_data, dict):
            raise ValueError("checkpoint-store head is missing model configuration")
        model_config = NativeTransformerConfig(**model_config_data)
        tokenizer_metadata = store_tokenizer_metadata
    elif args.resume:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("resume checkpoint has an unsupported schema")
        tokenizer_metadata = resume_payload.get("tokenizer_metadata") or {}
        tokenizer_name = tokenizer_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
        elif tokenizer_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("resume checkpoint has unsupported tokenizer metadata")
        model_config = NativeTransformerConfig(**resume_payload["model_config"])
        # The full checkpoint is loaded again by load_native_checkpoint below.
        # Drop this metadata-inspection copy before constructing the model so
        # large optimizer/model tensors do not remain resident during restore.
        del resume_payload
    else:
        samples = _build_tokenizer_corpus(
            train_documents,
            include_context=args.use_cognitive_context,
            max_bytes=args.tokenizer_sample_bytes,
            seed=args.tokenizer_sample_seed,
        )
        tokenizer = ByteBPETokenizer.train(
            samples,
            vocab_size=args.tokenizer_vocab_size,
        )
        if (
            args.profile == "adgi_48l"
            and tokenizer.vocab_size != args.tokenizer_vocab_size
        ):
            raise ValueError(
                f"32K foundation profile requested {args.tokenizer_vocab_size} "
                f"tokenizer entries but corpus produced {tokenizer.vocab_size}; "
                "increase and diversify --tokenizer-sample-bytes or review corpus "
                "quality before training"
            )
        tokenizer_metadata = None
        model_config = None

    train_source, validation_loader, manifest = build_stateful_text_dataloaders(
        args.data,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        include_cognitive_context=args.use_cognitive_context,
        max_context_tokens=args.max_context_tokens if args.use_cognitive_context else 0,
        language_sampling=args.language_sampling,
    )
    if store_head is not None or args.resume:
        if tokenizer_metadata.get("corpus") != manifest:
            raise ValueError("resume corpus/split/context manifest does not match checkpoint")
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError("resume checkpoint model vocabulary does not match tokenizer")
        if model_config.max_seq_len != args.max_seq_len + (
            args.max_context_tokens if args.use_cognitive_context else 0
        ):
            raise ValueError("resume sequence/context configuration does not match checkpoint")
    else:
        tokenizer_metadata = {
            **tokenizer.to_metadata(),
            "corpus": manifest,
            "tokenizer_sampling": {
                "strategy": "deterministic_document_language_stratified_byte_budget_v1",
                "seed": args.tokenizer_sample_seed,
                "requested_bytes": args.tokenizer_sample_bytes,
                "actual_bytes": sum(len(sample.encode("utf-8")) for sample in samples),
                "sample_count": len(samples),
                "sample_bytes_by_language": {
                    language: sum(
                        len(sample.encode("utf-8")) for sample in samples
                        if _language_bucket(sample) == language
                    )
                    for language in ("zh", "en", "other")
                },
            },
        }
        configured_seq_len = args.max_seq_len or profile_defaults["max_seq_len"]
        model_values = {
            "vocab_size": tokenizer.vocab_size,
            "d_model": args.d_model,
            "n_layers": args.layers,
            "n_heads": args.heads,
            "n_kv_heads": args.kv_heads,
            "d_ff": args.d_ff,
            "max_seq_len": configured_seq_len + (
                args.max_context_tokens if args.use_cognitive_context else 0
            ),
        }
        if args.profile == "adgi_48l":
            model_config = NativeTransformerConfig.adgi_48l_profile(**model_values)
        else:
            model_config = NativeTransformerConfig(**model_values)

    model = build_model(model_config)
    training_config = NativeTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    train_batch_factory = lambda provider: provider.iter_batches()

    if store is not None and store_head is not None:
        result = resume_native_training_from_store(
            store,
            args.session_id,
            model,
            owner=lease_owner,
            data_stateful=train_source,
            train_batch_factory=train_batch_factory,
            config=training_config,
            tokenizer_metadata=tokenizer_metadata,
            validation_batches=validation_loader,
            device=args.device,
            lease_seconds=args.lease_seconds,
            checkpoint_path=args.output,
        )
        model = result["model"]
        store_head_report = result["checkpoint_store_head"]
    elif store is not None:
        writer = NativeCheckpointStoreWriter(
            store,
            args.session_id,
            lease_owner,
            lease_seconds=args.lease_seconds,
        )
        try:
            result = train_native_transformer(
                model,
                None,
                train_batch_factory=train_batch_factory,
                data_stateful=train_source,
                require_rng_state=True,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=training_config,
                validation_batches=validation_loader,
                checkpoint_path=args.output,
                checkpoint_callback=writer,
                tokenizer_metadata=tokenizer_metadata,
                device=args.device,
            )
            store_head_report = writer.head
        finally:
            writer.close()
    else:
        result = train_native_transformer(
            model,
            None,
            train_batch_factory=train_batch_factory,
            data_stateful=train_source,
            require_rng_state=True,
            require_data_source_state=True,
            require_data_source_preflight=True,
            config=training_config,
            validation_batches=validation_loader,
            checkpoint_path=args.output,
            best_checkpoint_path=f"{args.output}.best",
            resume_from=args.resume,
            tokenizer_metadata=tokenizer_metadata,
            device=args.device,
        )
        store_head_report = None

    report = {
        "status": (
            "training_interrupted"
            if result["stopped_at_max_steps"] else "training_completed"
        ),
        "checkpoint": args.output,
        "best_checkpoint": result.get("best_checkpoint"),
        "best_validation_loss": result.get("best_validation_loss"),
        "best_validation_epoch": result.get("best_validation_epoch"),
        "global_step": result["global_step"],
        "completed_epochs": result["completed_epochs"],
        "stopped_at_max_steps": result["stopped_at_max_steps"],
        "checkpoint_may_be_stale": result["checkpoint_may_be_stale"],
        "history": result["history"],
        "corpus": manifest,
        "tokenizer": tokenizer.to_metadata(),
        "tokenizer_sampling": tokenizer_metadata.get("tokenizer_sampling"),
        "model_config": model_config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "data_source_state_restored": result["data_source_state_restored"],
        "data_source_preflight_performed": result["data_source_preflight_performed"],
        "warning": "Pretraining loss is not evidence of semantic understanding; use the live Chinese holdout benchmark.",
    }
    if store is not None:
        report["checkpoint_store"] = {
            "path": args.checkpoint_store,
            "session_id": args.session_id,
            "generation": store_head_report["generation"],
            "object_digest": store_head_report["object_digest"],
        }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
