"""Command-line entry point for ADGI-native text pretraining."""
# Keep the pretraining CLI as a source-level trigger for pilot workflow revisions.
from __future__ import annotations

import argparse
import json
import os
import random

import torch
from torch.utils.data import DataLoader, Subset

from .checkpoint_store import CheckpointStore
from .native_checkpoint_store import (
    NativeCheckpointStoreWriter,
    resume_native_training_from_store,
)
from .native_data import (
    build_stateful_text_dataloaders,
    load_text_documents,
    split_text_documents,
)
from .native_tokenizer import ByteBPETokenizer
from .native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    train_native_transformer,
    evaluate_native_transformer,
)
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model



def _evaluate_validation_by_language(
    model, validation_loader, *, device: str, cognitive_state_mode: str = "pooled"
):
    """Evaluate held-out next-token loss separately by decoded block language."""
    dataset = getattr(validation_loader, "dataset", None)
    buckets = getattr(dataset, "block_language_buckets", None)
    if not isinstance(buckets, list) or len(buckets) != len(dataset):
        raise ValueError(
            "validation dataset must expose one block_language_buckets entry per block"
        )
    batch_size = getattr(validation_loader, "batch_size", None) or 8
    collate_fn = getattr(validation_loader, "collate_fn", None)
    results = {}
    for language in ("zh", "en", "mixed", "other"):
        indices = [index for index, bucket in enumerate(buckets) if bucket == language]
        if not indices:
            results[language] = {
                "block_count": 0,
                "target_token_count": 0,
                "loss": None,
            }
            continue
        language_loader = DataLoader(
            Subset(dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )
        metrics = evaluate_native_transformer(
            model,
            language_loader,
            device=device,
            cognitive_state_mode=cognitive_state_mode,
        )
        results[language] = {"block_count": len(indices), **metrics}
    return results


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
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--tokenizer-type", choices=("bpe", "byte"), default="bpe", help="fresh-run tokenizer; resume runs restore the checkpoint tokenizer")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)
    parser.add_argument("--tokenizer-sample-seed", type=int, default=17)
    parser.add_argument("--language-sampling", choices=("none", "inverse_sqrt"), default="none")
    parser.add_argument("--device", default="cpu")
    return parser


def _language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    return "zh" if cjk >= latin else "en"


def _build_tokenizer_corpus(
    documents, *, include_context: bool, max_bytes: int, seed: int = 17
):
    """Build a deterministic, language-stratified byte-budgeted tokenizer sample."""
    if max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be positive")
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
    selected = []
    used = 0
    remaining_by_bucket = {}
    for key in active:
        budget = quotas[key]
        remaining_candidates = []
        for candidate in buckets[key]:
            if budget <= 0:
                remaining_candidates.append(candidate)
                continue
            raw = candidate.encode("utf-8")
            chunk = raw[:budget]
            sample = chunk.decode("utf-8", errors="ignore")
            actual = len(sample.encode("utf-8"))
            if actual:
                selected.append(sample)
                used += actual
                budget -= actual
            # Keep only the unconsumed suffix. The fill pass must never restart
            # from the beginning of a bucket or duplicate tokenizer evidence.
            remainder = candidate[len(sample):]
            if remainder:
                remaining_candidates.append(remainder)
        remaining_by_bucket[key] = remaining_candidates

    # Redistribute unused quotas across only the unconsumed suffixes. This
    # handles sparse language buckets and UTF-8 boundary slack without
    # repeatedly sampling the same prefix.
    if used < max_bytes:
        for key in active:
            for candidate in remaining_by_bucket[key]:
                remaining = max_bytes - used
                if remaining <= 0:
                    break
                raw = candidate.encode("utf-8")
                sample = raw[:remaining].decode("utf-8", errors="ignore")
                actual = len(sample.encode("utf-8"))
                if actual:
                    selected.append(sample)
                    used += actual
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
        elif store_tokenizer_metadata.get("kind") == ByteTokenizer.kind:
            tokenizer = ByteTokenizer.from_metadata(store_tokenizer_metadata)
        else:
            raise ValueError("checkpoint-store head has unsupported tokenizer metadata")
        model_config_data = store_metadata.get("model_config")
        if not isinstance(model_config_data, dict):
            raise ValueError("checkpoint-store head is missing model configuration")
        model_config = NativeTransformerConfig(**model_config_data)
        tokenizer_metadata = store_tokenizer_metadata
    elif args.resume:
        resume_payload = torch.load(args.resume, map_location=args.device, weights_only=True)
        if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("resume checkpoint has an unsupported schema")
        tokenizer_metadata = resume_payload.get("tokenizer_metadata") or {}
        tokenizer_name = tokenizer_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
        elif tokenizer_metadata.get("kind") == ByteTokenizer.kind:
            tokenizer = ByteTokenizer.from_metadata(tokenizer_metadata)
        else:
            raise ValueError("resume checkpoint has unsupported tokenizer metadata")
        model_config = NativeTransformerConfig(**resume_payload["model_config"])
    else:
        samples = None
        if args.tokenizer_type == "byte":
            tokenizer = ByteTokenizer()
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
    if store_head is not None or resume_payload is not None:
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
        }
        if samples is not None:
            tokenizer_metadata["tokenizer_sampling"] = {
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
            }
        model_config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.d_ff,
            max_seq_len=args.max_seq_len + (
                args.max_context_tokens if args.use_cognitive_context else 0
            ),
        )

    model = build_model(model_config)
    training_config = NativeTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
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
            require_data_source_state=True,
            require_data_source_preflight=True,
            config=training_config,
            validation_batches=validation_loader,
            checkpoint_path=args.output,
            resume_from=args.resume,
            tokenizer_metadata=tokenizer_metadata,
            device=args.device,
        )
        store_head_report = None

    validation_by_language = _evaluate_validation_by_language(
        model,
        validation_loader,
        device=args.device,
        cognitive_state_mode=training_config.cognitive_state_mode,
    )
    report = {
        "validation_by_language": validation_by_language,
        "status": (
            "training_interrupted"
            if result["stopped_at_max_steps"] else "training_completed"
        ),
        "checkpoint": args.output,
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
        "optimizer_state_restored": result["optimizer_state_restored"],
        "rng_state_restored": result["rng_state_restored"],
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
