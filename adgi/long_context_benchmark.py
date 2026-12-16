"""End-to-end UTF-8 long-context causal-LM training benchmark.

This is a real numerical training run, not a routing/proxy benchmark. The
default workload is exactly 614,400 source UTF-8 bytes and the canonical
48-layer ADGI profile. It intentionally performs two optimizer steps: the
first warms the zero-initialized LCSI gates; the second audits gradient flow
through the causal memory compressor/reducer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import time
from pathlib import Path

import torch

from .long_context_causal import (
    LongContextCausalTrainer,
    save_long_context_causal_checkpoint,
)
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


DEFAULT_SOURCE_BYTES = 614_400


def _load_exact_utf8_source(path: str | None, byte_count: int) -> bytes:
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 1:
        raise ValueError("byte_count must be a positive integer")
    if path:
        raw = Path(path).read_bytes()
        if len(raw) < byte_count:
            raise ValueError(f"source has {len(raw)} bytes; {byte_count} required")
        raw = raw[:byte_count]
        # Refuse to silently truncate through a multi-byte UTF-8 code point.
        raw.decode("utf-8", errors="strict")
        return raw
    pattern = b"ADGI-1.0 long-context causal language-model training benchmark. "
    repeats, remainder = divmod(byte_count, len(pattern))
    raw = pattern * repeats + pattern[:remainder]
    if len(raw) != byte_count:
        raise AssertionError("synthetic UTF-8 source byte count construction failed")
    raw.decode("utf-8", errors="strict")
    return raw


def _pack_token_ids(token_ids: list[int]) -> bytes:
    """Encode token IDs deterministically without requiring NumPy."""
    packed = bytearray(len(token_ids) * 4)
    for index, token_id in enumerate(token_ids):
        struct.pack_into("<I", packed, index * 4, int(token_id))
    return bytes(packed)


def _gradient_audit(model: torch.nn.Module, trainer: LongContextCausalTrainer) -> dict:
    layer_audit = []
    for index, layer in enumerate(model.layers):
        gradients = [p.grad for p in layer.parameters() if p.requires_grad]
        present = [grad for grad in gradients if grad is not None]
        finite = bool(present) and all(torch.isfinite(grad).all().item() for grad in present)
        nonzero = any(torch.count_nonzero(grad).item() > 0 for grad in present)
        layer_audit.append({
            "layer": index,
            "finite": finite,
            "nonzero": nonzero,
            "parameters_with_grad": len(present),
            "parameters_without_grad": len(gradients) - len(present),
        })
    for name, module in (
        ("chunk_compressor", trainer.chunk_compressor),
        ("memory_reducer", trainer.memory_reducer),
    ):
        gradients = [p.grad for p in module.parameters() if p.requires_grad]
        present = [grad for grad in gradients if grad is not None]
        layer_audit.append({
            "layer": name,
            "finite": bool(present) and all(torch.isfinite(grad).all().item() for grad in present),
            "nonzero": any(torch.count_nonzero(grad).item() > 0 for grad in present),
            "parameters_with_grad": len(present),
            "parameters_without_grad": len(gradients) - len(present),
        })
    return {
        "all_components_finite": all(item["finite"] for item in layer_audit),
        "all_components_nonzero": all(item["nonzero"] for item in layer_audit),
        "components": layer_audit,
    }


def run_benchmark(
    *,
    source_path: str | None = None,
    byte_count: int = DEFAULT_SOURCE_BYTES,
    chunk_size: int = 4096,
    device: str = "cpu",
    learning_rate: float = 1e-4,
    checkpoint_path: str | None = None,
    gradient_horizon_chunks: int | None = 8,
) -> dict:
    source = _load_exact_utf8_source(source_path, byte_count)
    source_kind = "provided_utf8_file" if source_path else "synthetic_compute_control"
    source_text = source.decode("utf-8", errors="strict")
    tokenizer = ByteTokenizer()
    token_ids = tokenizer.encode(source_text, add_bos=True, add_eos=True)
    if len(token_ids) != len(source) + 2:
        raise AssertionError("ByteTokenizer must emit exactly one token per source byte plus BOS/EOS")
    data_digest = hashlib.sha256(source).hexdigest()
    tokenizer_fingerprint = hashlib.sha256(b"byte-utf8-v1:vocab=260:bos=1:eos=2").hexdigest()

    config = NativeTransformerConfig.adgi_48l_profile(
        vocab_size=tokenizer.vocab_size,
        enable_lcsi=True,
        dropout=0.0,
    )
    model = build_model(config).to(device)
    trainer = LongContextCausalTrainer(
        model,
        chunk_size=chunk_size,
        memory_slots=16,
        chunk_latent_count=4,
        activation_checkpointing=True,
        gradient_horizon_chunks=gradient_horizon_chunks,
    ).to(device)
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=learning_rate)
    optimizer_config = {
        "class": "torch.optim.AdamW",
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "amsgrad": False,
        "grad_clip_norm": 1.0,
        "gradient_horizon_chunks": gradient_horizon_chunks,
    }
    tokenizer_metadata = {
        "tokenizer": "byte-utf8-v1",
        "vocab_size": tokenizer.vocab_size,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    reports = []
    gradient_audit = None
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        result = trainer.backward_document(input_ids)
        if not result["target_coverage_exactly_once"]:
            raise AssertionError("target coverage is not exactly once")
        if result["target_tokens"] != len(token_ids) - 1:
            raise AssertionError("target token count does not cover the complete shifted stream")
        if result["target_coverage_count"] != len(token_ids) - 1:
            raise AssertionError("target coverage count mismatch")
        if sum(result["chunk_target_counts"]) != len(token_ids) - 1:
            raise AssertionError("chunk target counts do not sum to the global target count")
        if not torch.isfinite(result["loss"]).item():
            raise FloatingPointError("causal LM loss is not finite")
        if not result.get("backward_performed"):
            raise RuntimeError("long-context benchmark did not perform backward")
        if step == 1:
            gradient_audit = _gradient_audit(model, trainer)
            if not gradient_audit["all_components_finite"]:
                raise FloatingPointError("non-finite or missing gradient in a physical layer/memory component")
            if not gradient_audit["all_components_nonzero"]:
                raise RuntimeError("zero gradient in a physical layer or causal-memory component")
        optimizer.step()
        reports.append({
            "step": step + 1,
            "loss": float(result["loss"].detach().cpu()),
            "lm_loss": float(result["lm_loss"].detach().cpu()),
            "target_tokens": result["target_tokens"],
            "processed_predictor_tokens": result["processed_tokens"],
            "chunk_count": len(result["chunk_ranges"]),
            "memory_updates": result["memory_updates"],
            "streaming_backward_windows": result.get("streaming_backward_windows", 1),
            "target_coverage_exactly_once": result["target_coverage_exactly_once"],
        })
        del result
    elapsed = time.perf_counter() - start_time

    token_digest = hashlib.sha256(_pack_token_ids(token_ids)).hexdigest()
    chunk_digests = []
    for start in range(0, len(token_ids) - 1, chunk_size):
        end = min(start + chunk_size, len(token_ids) - 1)
        chunk_bytes = _pack_token_ids(token_ids[start:end])
        chunk_digests.append({
            "range": [start, end],
            "token_count": end - start,
            "sha256": hashlib.sha256(chunk_bytes).hexdigest(),
        })

    if checkpoint_path:
        save_long_context_causal_checkpoint(
            checkpoint_path,
            trainer,
            optimizer=optimizer,
            tokenizer_fingerprint=tokenizer_fingerprint,
            data_manifest_sha256=data_digest,
            global_step=2,
            tokenizer_metadata=tokenizer_metadata,
            optimizer_config=optimizer_config,
        )

    cuda_memory = None
    if device.startswith("cuda"):
        cuda_memory = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    predictor_tokens = len(token_ids) - 1
    return {
        "status": "completed",
        "objective_id": trainer.objective_id,
        "profile_id": "adgi_48l",
        "physical_layers": config.n_layers,
        "source_bytes": len(source),
        "source_kind": source_kind,
        "semantic_corpus_evidence": source_path is not None,
        "source_sha256": data_digest,
        "tokenizer": "byte-utf8-v1",
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "token_count_including_bos_eos": len(token_ids),
        "token_ids_sha256": token_digest,
        "predictor_tokens": predictor_tokens,
        "target_tokens": predictor_tokens,
        "target_coverage_exactly_once": True,
        "chunk_size": chunk_size,
        "chunk_count": len(chunk_digests),
        "chunk_digests": chunk_digests,
        "forward_token_layer_evaluations_per_step": predictor_tokens * config.n_layers,
        "backward_recomputation": "activation-checkpointed; measured in end-to-end elapsed time",
        "direct_attention_span": chunk_size,
        "activation_checkpointing": True,
        "gradient_mode": "TBPTT" if gradient_horizon_chunks is not None else "FULL_BPTT",
        "gradient_horizon_chunks": gradient_horizon_chunks,
        "optimizer_steps": reports,
        "gradient_audit_after_gate_warmup": gradient_audit,
        "elapsed_seconds": elapsed,
        "predictor_tokens_per_second_including_two_steps": (
            predictor_tokens * 2 / elapsed if elapsed > 0 else None
        ),
        "cuda_memory": cuda_memory,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": device,
        },
        "checkpoint": checkpoint_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="optional UTF-8 source file; the first --bytes bytes are used")
    parser.add_argument("--bytes", type=int, default=DEFAULT_SOURCE_BYTES)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--checkpoint")
    parser.add_argument("--gradient-horizon-chunks", type=int, default=8)
    parser.add_argument("--full-bptt", action="store_true")
    args = parser.parse_args(argv)
    report = run_benchmark(
        source_path=args.data,
        byte_count=args.bytes,
        chunk_size=args.chunk_size,
        device=args.device,
        learning_rate=args.learning_rate,
        checkpoint_path=args.checkpoint,
        gradient_horizon_chunks=None if args.full_bptt else args.gradient_horizon_chunks,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
