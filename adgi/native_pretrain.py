"""Command-line entry point for ADGI-native text pretraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time

import torch

from .native_data import (
    build_text_dataloaders,
    load_text_documents,
    split_text_documents,
    corpus_fingerprint,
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
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, help="physical Transformer depth (defaults to 48; smoke profile defaults to 4)")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)
    parser.add_argument("--objective", choices=("SHORT_CONTEXT_CAUSAL_LM", "LONG_CONTEXT_CAUSAL_LM"), default="SHORT_CONTEXT_CAUSAL_LM")
    parser.add_argument("--profile", choices=("smoke", "adgi_48l"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--memory-slots", type=int, default=16)
    parser.add_argument("--chunk-latent-count", type=int, default=4)
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-horizon-chunks", type=int, default=8)
    parser.add_argument("--full-bptt", action="store_true")
    parser.add_argument("--device", default="cpu")
    return parser


def _resolve_layer_count(profile: str | None, requested_layers: int | None) -> int:
    """Resolve depth without making the smoke profile accidentally 48-layer."""
    if requested_layers is not None:
        return requested_layers
    return 4 if profile == "smoke" else 48


def _split_long_context_documents(documents, *, validation_fraction: float, seed: int):
    """Split long-context documents without fragmenting a single causal stream.

    A zero validation fraction is an explicit no-validation mode. It is required
    when a single large UTF-8 file must remain one contiguous training document.
    """
    if not documents:
        raise ValueError("long-context corpus contains no documents")
    if validation_fraction == 0:
        return list(documents), []
    return split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )


def _build_tokenizer_corpus(documents, *, include_context: bool, max_bytes: int):
    if max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be positive")
    remaining = max_bytes
    samples = []
    for document in documents:
        candidates = [document.text]
        if include_context:
            candidates.extend(item.text for item in document.context)
        for candidate in candidates:
            if remaining <= 0:
                break
            encoded = candidate.encode("utf-8")[:remaining]
            sample = encoded.decode("utf-8", errors="ignore")
            if sample:
                samples.append(sample)
                remaining -= len(encoded)
        if remaining <= 0:
            break
    if not samples:
        raise ValueError("training partition contains no tokenizer training text")
    return samples



def _gradient_group_report(parameters) -> dict:
    """Summarize actual backward gradients with bounded device synchronization."""
    trainable = [p for p in parameters if p.requires_grad]
    gradients = [p.grad.detach().float() for p in trainable if p.grad is not None]
    if gradients:
        finite_flags = torch.stack([torch.isfinite(g).all() for g in gradients])
        nonzero_flags = torch.stack([torch.count_nonzero(g) > 0 for g in gradients]) & finite_flags
        norms = torch.stack([torch.linalg.vector_norm(torch.nan_to_num(g)) for g in gradients])
        summary = torch.stack((finite_flags.sum().float(), nonzero_flags.sum().float(), torch.linalg.vector_norm(norms)))
        finite_count, nonzero_count, norm = summary.detach().cpu().tolist()
    else:
        finite_count = nonzero_count = norm = 0
    return {"trainable_parameters": len(trainable), "parameters_with_grad": len(gradients), "finite_gradient_tensors": int(finite_count), "nonzero_finite_gradient_tensors": int(nonzero_count), "finite_nonzero_gradient": bool(nonzero_count), "gradient_l2_norm": float(norm)}

def _long_context_gradient_report(trainer) -> dict:
    layers = [_gradient_group_report(layer.parameters()) for layer in trainer.model.layers]
    compressor = _gradient_group_report(trainer.chunk_compressor.parameters())
    reducer = _gradient_group_report(trainer.memory_reducer.parameters())
    return {"physical_layer_count": len(layers), "layers_with_finite_nonzero_grad": sum(x["finite_nonzero_gradient"] for x in layers), "per_layer_finite_nonzero_grad": [x["finite_nonzero_gradient"] for x in layers], "chunk_compressor": compressor, "memory_reducer": reducer}


def _run_long_context_objective(args) -> int:
    """Train the canonical chunked causal objective on each document as its own stream."""
    import hashlib
    from .long_context_causal import (
        LongContextCausalTrainer,
        save_long_context_causal_checkpoint,
        load_long_context_causal_checkpoint,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.use_cognitive_context:
        raise ValueError(
            "LONG_CONTEXT_CAUSAL_LM uses recurrent chunk memory, not document cognitive-context prefixes"
        )
    if args.batch_size != 1:
        raise ValueError("LONG_CONTEXT_CAUSAL_LM currently requires --batch-size 1 to preserve document boundaries")
    if args.max_seq_len < 2 or args.chunk_size < 2 or args.chunk_size > args.max_seq_len:
        raise ValueError("long-context chunk-size must be between 2 and max-seq-len")
    profile = args.profile or "adgi_48l"
    gradient_horizon = None if args.full_bptt else args.gradient_horizon_chunks
    if profile == "adgi_48l":
        if args.layers is not None and args.layers != 48:
            raise ValueError("canonical adgi_48l profile requires --layers 48; use --profile smoke for smaller test models")
        config = NativeTransformerConfig.adgi_48l_profile(
            vocab_size=args.tokenizer_vocab_size,
            d_model=args.d_model,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.d_ff,
            max_seq_len=args.max_seq_len,
            max_position_embeddings=1_000_000,
            enable_lcsi=True,
        )
    else:
        config = NativeTransformerConfig.adgi_test_profile(
            vocab_size=args.tokenizer_vocab_size,
            d_model=args.d_model,
            n_layers=_resolve_layer_count(profile, args.layers),
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.d_ff,
            max_seq_len=args.max_seq_len,
            max_position_embeddings=max(args.max_seq_len, 1_000_000),
            enable_lcsi=True,
        )
    documents = load_text_documents(args.data)
    train_documents, validation_documents = _split_long_context_documents(
        documents, validation_fraction=args.validation_fraction, seed=args.seed
    )
    if args.resume:
        payload = torch.load(args.resume, map_location=args.device, weights_only=True)
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        tokenizer_metadata = metadata.get("tokenizer")
        if not isinstance(tokenizer_metadata, dict):
            raise ValueError("long-context resume checkpoint is missing tokenizer metadata")
        if tokenizer_metadata.get("tokenizer") == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
        else:
            raise ValueError("long-context resume requires the saved ByteBPE tokenizer")
    else:
        samples = _build_tokenizer_corpus(
            train_documents, include_context=args.use_cognitive_context,
            max_bytes=args.tokenizer_sample_bytes,
        )
        tokenizer = ByteBPETokenizer.train(samples, vocab_size=args.tokenizer_vocab_size)
    config = NativeTransformerConfig(**{**config.to_dict(), "vocab_size": tokenizer.vocab_size})
    model = build_model(config).to(args.device)
    trainer = LongContextCausalTrainer(
        model, chunk_size=args.chunk_size, memory_slots=args.memory_slots,
        chunk_latent_count=args.chunk_latent_count,
        activation_checkpointing=args.activation_checkpointing,
        gradient_horizon_chunks=gradient_horizon,
    ).to(args.device)
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=args.learning_rate)
    optimizer_config = {
        "class": "torch.optim.AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "amsgrad": False,
        "grad_clip_norm": 1.0,
        "gradient_horizon_chunks": gradient_horizon,
        "backward_strategy": "WINDOWED_TBPTT" if gradient_horizon is not None else "FULL_BPTT",
    }
    tokenizer_fingerprint = hashlib.sha256(json.dumps(
        tokenizer.to_metadata(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")).hexdigest()
    data_digest = corpus_fingerprint(train_documents)
    global_step = 0
    if args.resume:
        restored = load_long_context_causal_checkpoint(
            args.resume, trainer, optimizer=optimizer,
            tokenizer_fingerprint=tokenizer_fingerprint,
            data_manifest_sha256=data_digest, map_location=args.device,
            optimizer_config=optimizer_config,
            tokenizer_metadata=tokenizer.to_metadata(),
        )
        global_step = restored["global_step"]
    history = []
    total_source_bytes = 0
    total_input_tokens = 0
    total_target_tokens = 0
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(args.device)
    started_at = time.perf_counter()
    trainer.train()
    for epoch in range(args.epochs):
        for document in train_documents:
            token_ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
            if len(token_ids) < 2:
                continue
            if len(token_ids) > (config.max_position_embeddings or config.max_seq_len):
                raise ValueError(
                    f"document {document.document_id!r} exceeds configured long-context position capacity"
                )
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            output = trainer.backward_document(input_ids)
            if not output["target_coverage_exactly_once"]:
                raise RuntimeError("long-context target positions were not covered exactly once")
            if not output.get("backward_performed"):
                raise RuntimeError("long-context trainer returned without performing backward")
            # TBPTT windows backpropagate immediately; gradients accumulate
            # until this single per-document clipping/optimizer step.
            # Measure real gradients before clipping and optimizer mutation.
            gradient_report = _long_context_gradient_report(trainer)
            torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            total_source_bytes += len(document.text.encode("utf-8"))
            total_input_tokens += len(token_ids)
            total_target_tokens += int(output["target_tokens"])
            history.append({
                "epoch": epoch + 1, "document_id": document.document_id,
                "loss": float(output["loss"].detach().cpu()),
                "tokens": len(token_ids), "target_tokens": output["target_tokens"],
                "chunks": len(output["chunk_ranges"]),
                "target_coverage_exactly_once": output["target_coverage_exactly_once"],
                "streaming_backward_windows": output.get("streaming_backward_windows", 1),
                "gradient_health": gradient_report,
            })
            if args.output:
                save_long_context_causal_checkpoint(
                    args.output, trainer, optimizer=optimizer,
                    tokenizer_fingerprint=tokenizer_fingerprint,
                    data_manifest_sha256=data_digest, global_step=global_step,
                    tokenizer_metadata=tokenizer.to_metadata(),
                    optimizer_config=optimizer_config,
                )
            if args.max_steps is not None and global_step >= args.max_steps:
                break
        if args.max_steps is not None and global_step >= args.max_steps:
            break
    validation_loss = None
    validation_target_tokens = 0
    validation_documents_evaluated = 0
    if validation_documents:
        was_training = trainer.training
        trainer.eval()
        validation_loss_sum = 0.0
        try:
            with torch.no_grad():
                for document in validation_documents:
                    token_ids = tokenizer.encode(document.text, add_bos=True, add_eos=True)
                    if len(token_ids) < 2:
                        continue
                    if len(token_ids) > (config.max_position_embeddings or config.max_seq_len):
                        raise ValueError(
                            f"validation document {document.document_id!r} exceeds configured long-context position capacity"
                        )
                    input_ids = torch.tensor([token_ids], dtype=torch.long, device=args.device)
                    evaluation = trainer(input_ids)
                    target_count = int(evaluation["target_tokens"])
                    if target_count <= 0 or not torch.isfinite(evaluation["lm_loss"]).item():
                        raise FloatingPointError("validation produced an empty or non-finite causal LM loss")
                    validation_loss_sum += float(evaluation["lm_loss"].float().cpu()) * target_count
                    validation_target_tokens += target_count
                    validation_documents_evaluated += 1
                    del evaluation
        finally:
            trainer.train(was_training)
        if validation_target_tokens:
            validation_loss = validation_loss_sum / validation_target_tokens
    elapsed_seconds = time.perf_counter() - started_at
    cuda_memory = None
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        cuda_memory = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        }
    report = {
        "status": "training_completed", "objective_id": trainer.objective_id,
        "profile": profile, "physical_layers": config.n_layers,
        "checkpoint": args.output, "global_step": global_step,
        "history": history, "train_documents": len(train_documents),
        "source_bytes_trained": total_source_bytes,
        "input_tokens": total_input_tokens,
        "target_tokens": total_target_tokens,
        "elapsed_seconds": elapsed_seconds,
        "target_tokens_per_second": total_target_tokens / elapsed_seconds if elapsed_seconds > 0 else None,
        "cuda_memory": cuda_memory,
        "validation_documents": len(validation_documents),
        "validation_documents_evaluated": validation_documents_evaluated,
        "validation_target_tokens": validation_target_tokens,
        "validation_loss": validation_loss,
        "validation_status": (
            "EVALUATED" if validation_loss is not None
            else "DISABLED_EXPLICITLY" if not validation_documents
            else "NO_VALID_TARGETS"
        ),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "data_manifest_sha256": hashlib.sha256(data_digest.encode("ascii")).hexdigest(),
        "chunk_size": args.chunk_size, "memory_slots": args.memory_slots,
        "chunk_latent_count": args.chunk_latent_count,
        "activation_checkpointing": args.activation_checkpointing,
        "gradient_mode": "TBPTT" if gradient_horizon is not None else "FULL_BPTT",
        "gradient_horizon_chunks": gradient_horizon,
        "backward_strategy": "WINDOWED_TBPTT" if gradient_horizon is not None else "FULL_BPTT",
        "warning": None if validation_loss is not None or not validation_documents else "Validation partition contained no evaluable targets.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.objective == "LONG_CONTEXT_CAUSAL_LM":
        return _run_long_context_objective(args)
    if args.profile == "adgi_48l":
        raise ValueError("adgi_48l profile is reserved for LONG_CONTEXT_CAUSAL_LM")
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
    else:
        samples = _build_tokenizer_corpus(
            train_documents,
            include_context=args.use_cognitive_context,
            max_bytes=args.tokenizer_sample_bytes,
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
        model_config = NativeTransformerConfig(**resume_payload["model_config"])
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
        model_config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            n_layers=_resolve_layer_count(args.profile, args.layers),
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.d_ff,
            max_seq_len=args.max_seq_len + (
                args.max_context_tokens if args.use_cognitive_context else 0
            ),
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
