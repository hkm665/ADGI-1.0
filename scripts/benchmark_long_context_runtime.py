"""Measure real 48-layer bounded long-context inference capacity.

This is a runtime compute/memory benchmark, not a language-quality benchmark.
Run each requested byte size in a fresh process so peak RSS is attributable to
that case, for example 100 KiB, 300 KiB, then 600 KiB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import struct
import platform
import resource
import time
from pathlib import Path

import torch

from adgi.causal_memory_runtime import CausalMemoryRuntime
from adgi.long_context_runtime import LongContextRuntime
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_training import load_native_checkpoint
from adgi.long_context_causal import (LongContextCausalTrainer, LONG_CONTEXT_CAUSAL_CHECKPOINT_SCHEMA, _long_context_checkpoint_identity)


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


def _source(byte_count: int) -> bytes:
    pattern = b"ADGI long-context runtime capacity measurement; source evidence stays exact. "
    return (pattern * ((byte_count + len(pattern) - 1) // len(pattern)))[:byte_count]


def _load_source(input_file: str = "", expected_bytes: int | None = None):
    if expected_bytes is not None and not 1 <= expected_bytes <= 614400:
        raise ValueError("--bytes must be between 1 and 614400")
    if input_file:
        raw = Path(input_file).read_bytes()
        if not 1 <= len(raw) <= 614400:
            raise ValueError("--input-file must contain between 1 and 614400 bytes")
        if expected_bytes is not None and len(raw) != expected_bytes:
            raise ValueError("--bytes does not match the actual --input-file byte count")
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError("--input-file must contain valid UTF-8") from exc
        return raw, "supplied_utf8_file", Path(input_file).name
    byte_count = expected_bytes if expected_bytes is not None else 102400
    return _source(byte_count), "synthetic_ascii_control", None


def _file_identity(path: str):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("checkpoint path must be a regular non-symlink file")
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    finally:
        os.close(fd)


def _file_sha256_with_identity(path: str):
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("checkpoint path must be a regular non-symlink file")
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(fd)
        after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        if identity != after_identity:
            raise ValueError("checkpoint changed while hashing")
        return digest.hexdigest(), identity
    finally:
        os.close(fd)


def _file_sha256(path: str) -> str:
    return _file_sha256_with_identity(path)[0]


def _tokenizer_fingerprint_from_metadata(metadata: dict) -> str:
    if not isinstance(metadata, dict):
        raise TypeError("tokenizer metadata must be a JSON object")
    tokenizer_id = metadata.get("tokenizer")
    if tokenizer_id == "byte-utf8-v1" or metadata.get("kind") == "byte-utf8-v1":
        if metadata.get("vocab_size") != 260:
            raise ValueError("byte tokenizer metadata has an invalid vocab_size")
        core = {
            key: value for key, value in metadata.items()
            if key not in ("corpus", "adgi_training_identity")
        }
        encoded = json.dumps(
            core, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    if tokenizer_id == ByteBPETokenizer.tokenizer_id:
        ByteBPETokenizer.from_metadata(metadata)
        core = {key: value for key, value in metadata.items()
                if key not in ("corpus", "adgi_training_identity")}
        encoded = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    raise ValueError(f"unsupported runtime tokenizer metadata: {tokenizer_id!r}")


def _load_tokenizer_from_metadata(metadata: dict):
    fingerprint = _tokenizer_fingerprint_from_metadata(metadata)
    if metadata.get("tokenizer") == "byte-utf8-v1" or metadata.get("kind") == "byte-utf8-v1":
        return ByteTokenizer(), fingerprint
    return ByteBPETokenizer.from_metadata(metadata), fingerprint


def _load_trained_causal_memory_checkpoint(
    path: str,
    model,
    tokenizer_metadata: dict,
    *,
    chunk_tokens: int,
    memory_capacity: int,
    memory_slots: int,
):
    """Restore a trained Transformer + causal-retrieval memory checkpoint by exact identity."""
    before_identity = _file_identity(path)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if before_identity != _file_identity(path):
        raise ValueError("causal-memory checkpoint changed while it was being loaded")
    if not isinstance(payload, dict) or payload.get("schema") != LONG_CONTEXT_CAUSAL_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported LONG_CONTEXT_CAUSAL_LM checkpoint schema")
    identity = payload.get("identity")
    if not isinstance(identity, dict) or identity.get("memory_backend") != "causal_retrieval":
        raise ValueError("causal-memory checkpoint must use the trained causal_retrieval backend")
    if not isinstance(identity.get("tokenizer_fingerprint"), str) or not isinstance(identity.get("data_manifest_sha256"), str):
        raise ValueError("causal-memory checkpoint is missing tokenizer/data identity")
    supplied_tokenizer_fingerprint = _tokenizer_fingerprint_from_metadata(tokenizer_metadata)
    if identity.get("tokenizer_fingerprint") != supplied_tokenizer_fingerprint:
        raise ValueError("causal-memory checkpoint tokenizer fingerprint does not match supplied tokenizer metadata")
    trainer = LongContextCausalTrainer(
        model,
        chunk_size=chunk_tokens,
        memory_slots=memory_capacity,
        chunk_latent_count=identity.get("chunk_latent_count", 4),
        activation_checkpointing=identity.get("activation_checkpointing", False),
        gradient_horizon_chunks=identity.get("gradient_horizon_chunks"),
        memory_backend="causal_retrieval",
        causal_retrieval_slots=memory_slots,
        causal_temporal_decay=identity.get("causal_temporal_decay", 1e-4),
        memory_aux_loss_coefficient=identity.get("memory_aux_loss_coefficient", 0.05),
    )
    expected_identity = _long_context_checkpoint_identity(
        trainer,
        tokenizer_fingerprint=supplied_tokenizer_fingerprint,
        data_manifest_sha256=identity["data_manifest_sha256"],
        optimizer_config=identity.get("optimizer_config"),
        tokenizer_metadata=tokenizer_metadata,
    )
    if identity != expected_identity:
        raise ValueError("causal-memory checkpoint identity does not match model/tokenizer/chunk/memory configuration")
    trainer_state = payload.get("trainer_state")
    global_step = payload.get("global_step")
    if not isinstance(trainer_state, dict) or isinstance(global_step, bool) or not isinstance(global_step, int) or global_step <= 0:
        raise ValueError("trained causal-memory checkpoint requires a positive global_step and trainer state")
    optimizer_state = payload.get("optimizer_state")
    if (
        not isinstance(optimizer_state, dict)
        or not isinstance(optimizer_state.get("state"), dict)
        or not optimizer_state["state"]
        or not isinstance(optimizer_state.get("param_groups"), list)
        or not optimizer_state["param_groups"]
    ):
        raise ValueError("causal-memory checkpoint is missing optimizer update state")
    optimizer_steps = []
    for parameter_state in optimizer_state["state"].values():
        if not isinstance(parameter_state, dict) or "step" not in parameter_state:
            continue
        step_value = parameter_state["step"]
        if isinstance(step_value, torch.Tensor):
            if step_value.numel() != 1:
                continue
            step_value = step_value.item()
        if isinstance(step_value, (int, float)) and not isinstance(step_value, bool):
            optimizer_steps.append(float(step_value))
    if not optimizer_steps or max(optimizer_steps) <= 0:
        raise ValueError("causal-memory checkpoint contains no completed optimizer update")
    if max(optimizer_steps) != global_step or any(step > global_step for step in optimizer_steps):
        raise ValueError("causal-memory optimizer step counters do not match global_step")
    # Preflight the complete state schema before load_state_dict: PyTorch may copy
    # matching tensors before reporting a later missing/extra/shape-mismatched key.
    # This keeps a rejected checkpoint from leaving the model partially restored.
    expected_state = trainer.state_dict()
    if set(trainer_state) != set(expected_state):
        raise ValueError("causal-memory checkpoint trainer state keys do not match the model")
    for name, expected_tensor in expected_state.items():
        supplied_tensor = trainer_state[name]
        if (
            not isinstance(supplied_tensor, torch.Tensor)
            or supplied_tensor.shape != expected_tensor.shape
            or supplied_tensor.dtype != expected_tensor.dtype
        ):
            raise ValueError(f"causal-memory checkpoint tensor schema mismatch: {name}")
    trainer.to(next(model.parameters()).device)
    trainer.load_state_dict(trainer_state, strict=True)
    trainer.eval()
    checkpoint_sha256, hashed_identity = _file_sha256_with_identity(path)
    if before_identity != hashed_identity:
        raise ValueError("causal-memory checkpoint identity changed between restore and hashing")
    del payload
    return trainer, global_step, checkpoint_sha256, expected_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=None,
                        help="expected UTF-8 source byte count; maximum 614400")
    parser.add_argument("--input-file", default="", help="use this exact UTF-8 source file instead of synthetic ASCII control data")
    parser.add_argument("--chunk-tokens", type=int, default=4096)
    parser.add_argument("--checkpoint", default="", help="load a trained canonical 48-layer checkpoint; requires --tokenizer-metadata")
    parser.add_argument("--causal-memory-checkpoint", default="", help="load a trained LONG_CONTEXT_CAUSAL_LM checkpoint containing both Transformer and causal-retrieval memory state")
    parser.add_argument("--tokenizer-metadata", default="",
                        help="JSON ByteBPETokenizer metadata exported by the trained model; omitted means the untrained byte fallback")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--causal-memory", action="store_true",
                        help="include randomly initialized LCSI memory wiring; not a quality test")
    parser.add_argument("--memory-capacity", type=int, default=64)
    parser.add_argument("--memory-slots", type=int, default=8)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    try:
        raw, source_origin, source_file_name = _load_source(args.input_file, args.bytes)
    except ValueError as exc:
        parser.error(str(exc))
    if args.chunk_tokens <= 0 or args.cpu_threads <= 0:
        parser.error("--chunk-tokens and --cpu-threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)

    if (args.checkpoint or args.causal_memory_checkpoint) and not args.tokenizer_metadata:
        parser.error("trained checkpoints require --tokenizer-metadata exported from the same tokenizer artifact")
    if args.checkpoint and args.causal_memory_checkpoint:
        parser.error("use either --checkpoint or --causal-memory-checkpoint, not both")
    if args.causal_memory and args.causal_memory_checkpoint:
        parser.error("--causal-memory and --causal-memory-checkpoint are mutually exclusive")
    if args.tokenizer_metadata:
        metadata_path = Path(args.tokenizer_metadata)
        try:
            tokenizer_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            tokenizer, tokenizer_fingerprint = _load_tokenizer_from_metadata(tokenizer_metadata)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            parser.error(f"invalid tokenizer metadata: {exc}")
        tokenizer_source = "external_metadata_file"
    else:
        tokenizer = ByteBPETokenizer()
        tokenizer_metadata = tokenizer.to_metadata()
        tokenizer_fingerprint = None
        tokenizer_source = "untrained_byte_fallback"

    torch.manual_seed(20261217)
    enable_lcsi = bool(args.causal_memory or args.causal_memory_checkpoint)
    config = NativeTransformerConfig.adgi_48l_profile(
        vocab_size=tokenizer.vocab_size,
        enable_lcsi=enable_lcsi,
    )
    if args.chunk_tokens > config.max_seq_len:
        parser.error("--chunk-tokens cannot exceed canonical max_seq_len (4096)")
    model = build_model(config).to(device).eval()
    checkpoint_sha256 = None
    causal_memory_checkpoint_sha256 = None
    causal_memory_weights = "not_enabled"
    causal_trainer = None
    causal_training_identity = None
    global_step = None
    memory = None
    if args.causal_memory_checkpoint:
        try:
            causal_trainer, global_step, checkpoint_sha256, causal_training_identity = _load_trained_causal_memory_checkpoint(
                args.causal_memory_checkpoint,
                model,
                tokenizer_metadata,
                chunk_tokens=args.chunk_tokens,
                memory_capacity=args.memory_capacity,
                memory_slots=args.memory_slots,
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        model = causal_trainer.model
        memory = causal_trainer.causal_memory_runtime
        if memory is None:
            parser.error("causal-memory checkpoint did not restore a causal memory runtime")
        memory.eval()
        causal_memory_checkpoint_sha256 = checkpoint_sha256
        model_weights = "loaded_from_long_context_causal_checkpoint"
        causal_memory_weights = "loaded_from_long_context_causal_checkpoint"
    elif args.checkpoint:
        restored = load_native_checkpoint(args.checkpoint, model, map_location=device)
        if dict(restored.get("tokenizer_metadata") or {}) != dict(tokenizer_metadata):
            parser.error("checkpoint tokenizer metadata does not match --tokenizer-metadata")
        checkpoint_sha256 = _file_sha256(args.checkpoint)
        model_weights = "loaded_from_native_checkpoint"
    else:
        model_weights = "seeded_random_initialization"
    if args.causal_memory and memory is None:
        memory = CausalMemoryRuntime(
            d_model=config.d_model,
            n_heads=config.n_heads,
            capacity=args.memory_capacity,
            retrieval_slots=min(args.memory_slots, args.memory_capacity),
        ).to(device).eval()
        causal_memory_weights = "random_initialization"

    runtime = LongContextRuntime(
        model,
        tokenizer,
        chunk_tokens=args.chunk_tokens,
        max_input_bytes=614400,
        max_retained_bytes=614400,
        require_48_layers=True,
        causal_memory=memory,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    layer_execution_counts = [0 for _ in model.layers]
    hook_handles = [
        layer.register_forward_hook(
            lambda _module, _inputs, _output, index=index: layer_execution_counts.__setitem__(
                index, layer_execution_counts[index] + 1
            )
        )
        for index, layer in enumerate(model.layers)
    ]
    started = time.perf_counter()
    try:
        source = runtime.process_bytes("capacity-benchmark-source", raw)
    finally:
        for handle in hook_handles:
            handle.remove()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    evidence = b"".join(runtime.get_evidence_bytes(span) for span in source.spans)
    token_ids = tokenizer.encode(raw.decode("utf-8", errors="strict"), add_bos=False, add_eos=False)
    token_ids_sha256 = hashlib.sha256(
        b"".join(struct.pack("<I", int(token_id)) for token_id in token_ids)
    ).hexdigest()
    tokenizer_metadata_sha256 = hashlib.sha256(
        json.dumps(tokenizer_metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if evidence != raw:
        raise AssertionError("source evidence reconstruction mismatch")
    if len(layer_execution_counts) != 48 or any(count != len(source.spans) for count in layer_execution_counts):
        raise AssertionError("not every physical layer executed exactly once per inference window")
    if sum(span.token_end - span.token_start for span in source.spans) != source.token_count:
        raise AssertionError("token coverage is not exact")
    limitations = [
        "This benchmark establishes the compute path, not semantic quality.",
        "Tokenizer metadata presence is recorded; production corpus/license provenance is not certified by this benchmark.",
        "If --tokenizer-metadata is omitted, the benchmark uses the untrained byte fallback and is not production-tokenizer evidence.",
        "If neither trained checkpoint option is supplied, model weights are seeded random initialization and are compute-only evidence.",
        "If --causal-memory is used without --causal-memory-checkpoint, memory weights are random and only wiring/compute is tested.",
        "One source per fresh process; session restart persistence is not tested.",
        "Peak RSS is process high-water mark; run each byte size in a separate process for comparable measurements.",
    ]
    if source_origin == "synthetic_ascii_control":
        limitations.insert(0, "Synthetic ASCII source does not establish semantic quality.")

    result = {
        "schema_version": "adgi-long-context-runtime-capacity-v1",
        "status": "completed",
        "scope": "real 48-layer model forward/inference capacity; no language-quality claim",
        "model_weights": model_weights,
        "checkpoint_sha256": checkpoint_sha256,
        "source_bytes": len(raw),
        "source_origin": source_origin,
        "source_file_name": source_file_name,
        "source_sha256": source.sha256,
        "token_count": source.token_count,
        "token_ids_sha256": token_ids_sha256,
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "source": tokenizer_source,
            "metadata_provided": bool(args.tokenizer_metadata),
            "vocab_size": tokenizer.vocab_size,
            "metadata_sha256": tokenizer_metadata_sha256,
            "metadata_file": Path(args.tokenizer_metadata).name if args.tokenizer_metadata else None,
            "qualified_production_tokenizer": False,
        },
        "window_count": len(source.spans),
        "chunk_tokens": args.chunk_tokens,
        "layer_execution_counts": layer_execution_counts,
        "all_48_layers_verified_per_window": (
            len(layer_execution_counts) == 48
            and all(count == len(source.spans) for count in layer_execution_counts)
        ),
        "exact_source_evidence_reconstruction": evidence == raw,
        "exact_token_coverage": sum(
            span.token_end - span.token_start for span in source.spans
        ) == source.token_count,
        "elapsed_seconds": elapsed,
        "bytes_per_second": len(raw) / max(elapsed, 1e-12),
        "tokens_per_second": source.token_count / max(elapsed, 1e-12),
        "peak_rss_bytes": _peak_rss_bytes(),
        "device": str(device),
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "model": {
            "n_layers": config.n_layers,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_kv_heads": config.n_kv_heads,
            "d_ff": config.d_ff,
            "max_seq_len": config.max_seq_len,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        },
        "causal_memory_enabled": memory is not None,
        "causal_memory_weights": causal_memory_weights,
        "causal_memory_checkpoint_sha256": causal_memory_checkpoint_sha256,
        "causal_training_global_step": global_step,
        "causal_training_identity": causal_training_identity,
        "causal_memory_config": ({
            "capacity": causal_trainer.memory_slots,
            "retrieval_slots": causal_trainer.causal_retrieval_slots,
            "temporal_decay": causal_trainer.causal_temporal_decay,
            "chunk_size": causal_trainer.chunk_size,
            "gradient_horizon_chunks": causal_trainer.gradient_horizon_chunks,
            "objective_id": causal_trainer.objective_id,
        } if causal_trainer is not None else None),
        "limitations": limitations,
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    print(encoded, end="")
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
