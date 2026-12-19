"""End-to-end UTF-8 long-context causal-LM training benchmark.

This is a real numerical training run, not a routing/proxy benchmark. The
default workload is sized to exactly 128K tokens including BOS/EOS for this
benchmark's byte tokenizer; this is a first-stable-milestone training probe,
not a general tokenizer-to-byte equivalence claim. It intentionally performs two optimizer steps: the
first warms the zero-initialized LCSI gates; the second audits gradient flow
through the causal memory compressor/reducer.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import struct
import time
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# PyTorch is optional for base installs. Import it only when the runtime
# is available; argparse --help must remain usable without the native extra.
_NATIVE_IMPORT_ERROR = None
try:
    import torch

    from .long_context_causal import (
        LongContextCausalTrainer,
        load_long_context_causal_checkpoint,
        save_long_context_causal_checkpoint,
    )
    from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
    _NATIVE_IMPORT_ERROR = exc


DEFAULT_SOURCE_TOKENS = 128 * 1024
# ByteTokenizer adds one BOS and one EOS token.
DEFAULT_SOURCE_BYTES = DEFAULT_SOURCE_TOKENS - 2


def _load_exact_utf8_source(path: str | None, byte_count: int) -> bytes:
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 2:
        raise ValueError("byte_count must be an integer >= 2")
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


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Bytes of a flat uint8 tensor; NumPy is an optional accelerator only."""
    try:
        import numpy as _numpy
    except ImportError:
        return bytes(tensor.tolist())
    return _numpy.asarray(tensor).tobytes()


def _state_digest(value: object) -> str:
    """Deterministic SHA-256 over nested dict/list/tensor state."""
    hasher = hashlib.sha256()

    def visit(node: object) -> None:
        if isinstance(node, dict):
            hasher.update(b"dict{")
            for key in sorted(node, key=lambda item: str(item)):
                hasher.update(repr(key).encode("utf-8"))
                hasher.update(b"=")
                visit(node[key])
                hasher.update(b";")
            hasher.update(b"}")
            return
        if isinstance(node, (list, tuple)):
            hasher.update(b"seq[")
            for item in node:
                visit(item)
                hasher.update(b",")
            hasher.update(b"]")
            return
        if torch.is_tensor(node):
            flat = node.detach().cpu().reshape(-1).contiguous()
            if flat.numel() == 0:
                raw = b""
            elif flat.dtype.is_floating_point:
                raw = _tensor_bytes(flat.to(torch.float64).contiguous().view(torch.uint8))
            else:
                raw = _tensor_bytes(flat.to(torch.int64).contiguous().view(torch.uint8))
            hasher.update(b"tensor")
            hasher.update(str(tuple(node.shape)).encode("utf-8"))
            hasher.update(str(node.dtype).encode("utf-8"))
            hasher.update(raw)
            return
        hasher.update(repr(node).encode("utf-8"))

    visit(value)
    return hasher.hexdigest()


def _checkpoint_round_trip(
    checkpoint_path: str,
    *,
    config: NativeTransformerConfig,
    chunk_size: int,
    gradient_horizon_chunks: int | None,
    tokenizer_fingerprint: str,
    data_manifest_sha256: str,
    tokenizer_metadata: dict,
    optimizer_config: dict,
    learning_rate: float,
    expected_global_step: int,
    expected_trainer_digest: str,
    expected_optimizer_digest: str,
    device: str = "cpu",
) -> dict:
    """Reload the just-written checkpoint into fresh objects and audit the restore.

    Two separate claims are kept apart: (a) the on-disk checkpoint restores the
    post-step trainer and optimizer exactly, and (b) an identity mismatch is
    rejected before any trainer/optimizer state is mutated.
    """
    def fresh_objects():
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
        return trainer, optimizer

    trainer, optimizer = fresh_objects()
    fresh_trainer_digest = _state_digest(trainer.state_dict())
    fresh_optimizer_digest = _state_digest(optimizer.state_dict())

    restored = load_long_context_causal_checkpoint(
        checkpoint_path,
        trainer,
        optimizer=optimizer,
        tokenizer_fingerprint=tokenizer_fingerprint,
        data_manifest_sha256=data_manifest_sha256,
        optimizer_config=optimizer_config,
        tokenizer_metadata=tokenizer_metadata,
        map_location=device,
    )
    restored_trainer_digest = _state_digest(trainer.state_dict())
    restored_optimizer_digest = _state_digest(optimizer.state_dict())

    persisted = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    persisted_metadata = persisted.get("metadata", {}).get("tokenizer")
    persisted_optimizer_config = (
        persisted.get("identity", {}).get("optimizer_config")
        if isinstance(persisted.get("identity"), dict)
        else None
    )

    guards = []

    def _guard(name: str, **overrides: object) -> None:
        before_trainer = _state_digest(trainer.state_dict())
        before_optimizer = _state_digest(optimizer.state_dict())
        rejected = False
        message = None
        kwargs = {
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "data_manifest_sha256": data_manifest_sha256,
            "optimizer_config": optimizer_config,
            "tokenizer_metadata": tokenizer_metadata,
        }
        kwargs.update(overrides)
        try:
            load_long_context_causal_checkpoint(
                checkpoint_path,
                trainer,
                optimizer=optimizer,
                map_location=device,
                **kwargs,
            )
        except ValueError as exc:
            rejected = True
            message = str(exc)
        after_trainer = _state_digest(trainer.state_dict())
        after_optimizer = _state_digest(optimizer.state_dict())
        guards.append({
            "guard": name,
            "identity_rejected": rejected,
            "error": message,
            "trainer_state_unchanged": before_trainer == after_trainer,
            "optimizer_state_unchanged": before_optimizer == after_optimizer,
        })

    _guard(
        "changed_optimizer_learning_rate",
        optimizer_config=dict(optimizer_config, learning_rate=float(learning_rate) * 2.0),
    )
    _guard("changed_tokenizer_fingerprint", tokenizer_fingerprint="0" * 64)
    _guard("changed_tokenizer_metadata", tokenizer_metadata=dict(tokenizer_metadata, vocab_size=tokenizer_metadata["vocab_size"] + 1))
    _guard("changed_data_manifest_sha256", data_manifest_sha256="0" * 64)

    identity_guarded = all(
        item["identity_rejected"]
        and item["trainer_state_unchanged"]
        and item["optimizer_state_unchanged"]
        for item in guards
    )
    restores_exactly = (
        restored["global_step"] == expected_global_step
        and restored_trainer_digest == expected_trainer_digest
        and restored_optimizer_digest == expected_optimizer_digest
    )
    return {
        "status": "passed" if (restores_exactly and identity_guarded) else "failed",
        "checkpoint_path": checkpoint_path,
        "saved_global_step": expected_global_step,
        "restored_global_step": restored["global_step"],
        "saved_trainer_state_sha256": expected_trainer_digest,
        "restored_trainer_state_sha256": restored_trainer_digest,
        "saved_optimizer_state_sha256": expected_optimizer_digest,
        "restored_optimizer_state_sha256": restored_optimizer_digest,
        "trainer_state_restored_exactly": restored_trainer_digest == expected_trainer_digest,
        "optimizer_state_restored_exactly": restored_optimizer_digest == expected_optimizer_digest,
        "fresh_objects_were_distinct_before_load": (
            fresh_trainer_digest != expected_trainer_digest
            and fresh_optimizer_digest != expected_optimizer_digest
        ),
        "persisted_tokenizer_metadata_matches": persisted_metadata == tokenizer_metadata,
        "persisted_optimizer_config_matches": persisted_optimizer_config == optimizer_config,
        "tokenizer_metadata_is_identity_checked": True,
        "identity_guards": guards,
        "identity_rejects_before_state_mutation": identity_guarded,
        "scope": (
            "fresh Python process restored the on-disk checkpoint written by this run; "
            "not evidence that the 128K-token first-stable-milestone optimizer run has completed"
        ),
    }


def _checkpoint_round_trip_fresh_process(
    checkpoint_path: str,
    *,
    config: NativeTransformerConfig,
    chunk_size: int,
    gradient_horizon_chunks: int | None,
    tokenizer_fingerprint: str,
    data_manifest_sha256: str,
    tokenizer_metadata: dict,
    optimizer_config: dict,
    learning_rate: float,
    expected_global_step: int,
    expected_trainer_digest: str,
    expected_optimizer_digest: str,
    device: str = "cpu",
) -> dict:
    """Run checkpoint restoration in a separate Python interpreter."""
    payload = {
        "checkpoint_path": checkpoint_path,
        "config": config.to_dict(),
        "chunk_size": chunk_size,
        "gradient_horizon_chunks": gradient_horizon_chunks,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "data_manifest_sha256": data_manifest_sha256,
        "tokenizer_metadata": tokenizer_metadata,
        "optimizer_config": optimizer_config,
        "learning_rate": learning_rate,
        "expected_global_step": expected_global_step,
        "expected_trainer_digest": expected_trainer_digest,
        "expected_optimizer_digest": expected_optimizer_digest,
        "device": device,
        "parent_process_id": os.getpid(),
    }
    root = Path(__file__).resolve().parents[1]
    payload_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".json", prefix="adgi-roundtrip-",
            dir=str(root), delete=False
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
            payload_path = handle.name
        completed = subprocess.run(
            [sys.executable, "-m", "adgi.checkpoint_roundtrip_worker", payload_path],
            cwd=str(root), capture_output=True, text=True, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "fresh-process checkpoint round-trip worker failed "
                f"(exit={completed.returncode}): {completed.stderr[-4000:]}"
            )
        report = json.loads(completed.stdout)
        report["parent_process_id"] = os.getpid()
        report["fresh_process"] = report.get("round_trip_process_id") != os.getpid()
        if not report["fresh_process"]:
            raise AssertionError("checkpoint round-trip did not execute in a fresh process")
        return report
    finally:
        if payload_path is not None:
            try:
                os.unlink(payload_path)
            except FileNotFoundError:
                pass


def run_benchmark(
    *,
    source_path: str | None = None,
    byte_count: int = DEFAULT_SOURCE_BYTES,
    chunk_size: int = 4096,
    device: str = "cpu",
    learning_rate: float = 1e-4,
    checkpoint_path: str | None = None,
    gradient_horizon_chunks: int | None = 8,
    model_config: NativeTransformerConfig | None = None,
) -> dict:
    if torch is None:
        raise RuntimeError(
            'ADGI native runtime requires the optional dependency: '
            'pip install "adgi[native]"'
        )
    source = _load_exact_utf8_source(source_path, byte_count)
    source_kind = "provided_utf8_file" if source_path else "synthetic_compute_control"
    source_text = source.decode("utf-8", errors="strict")
    tokenizer = ByteTokenizer()
    token_ids = tokenizer.encode(source_text, add_bos=True, add_eos=True)
    if len(token_ids) != len(source) + 2:
        raise AssertionError("ByteTokenizer must emit exactly one token per source byte plus BOS/EOS")
    data_digest = hashlib.sha256(source).hexdigest()
    tokenizer_fingerprint = hashlib.sha256(b"byte-utf8-v1:vocab=260:bos=1:eos=2").hexdigest()

    # Production/CLI runs use the canonical 48-layer profile. Tests may inject
    # the explicit small profile to verify checkpoint semantics without paying
    # for repeated 48-layer CPU construction in every unit-test process.
    config = model_config or NativeTransformerConfig.adgi_48l_profile(
        vocab_size=tokenizer.vocab_size,
        enable_lcsi=True,
        dropout=0.0,
    )
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model_config vocab_size must match the byte tokenizer")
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
    objective_id = trainer.objective_id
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

    round_trip = None
    if checkpoint_path:
        saved_trainer_digest = _state_digest(trainer.state_dict())
        saved_optimizer_digest = _state_digest(optimizer.state_dict())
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
        # Release the trained objects before rebuilding them from disk: holding two
        # 48-layer trainers at once is not affordable at the memory floor this
        # benchmark targets, and the round-trip only needs their state digests.
        model = trainer = optimizer = None
        gc.collect()
        round_trip = _checkpoint_round_trip_fresh_process(
            checkpoint_path,
            config=config,
            chunk_size=chunk_size,
            gradient_horizon_chunks=gradient_horizon_chunks,
            tokenizer_fingerprint=tokenizer_fingerprint,
            data_manifest_sha256=data_digest,
            tokenizer_metadata=tokenizer_metadata,
            optimizer_config=optimizer_config,
            learning_rate=learning_rate,
            expected_global_step=2,
            expected_trainer_digest=saved_trainer_digest,
            expected_optimizer_digest=saved_optimizer_digest,
            device=device,
        )
        if round_trip["status"] != "passed":
            raise AssertionError("benchmark checkpoint round-trip did not pass")
        gc.collect()

    cuda_memory = None
    if device.startswith("cuda"):
        cuda_memory = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    predictor_tokens = len(token_ids) - 1
    return {
        "status": "completed",
        "objective_id": objective_id,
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
        "checkpoint_round_trip": round_trip,
        "checkpoint_round_trip_status": (
            round_trip["status"] if round_trip is not None else "not_requested"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="optional UTF-8 source file; the first --bytes bytes are used")
    parser.add_argument("--bytes", type=int, default=DEFAULT_SOURCE_BYTES)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--device", default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--checkpoint")
    parser.add_argument("--gradient-horizon-chunks", type=int, default=8)
    parser.add_argument("--full-bptt", action="store_true")
    args = parser.parse_args(argv)
    if torch is None:
        raise SystemExit(
            'ADGI native runtime requires the optional dependency: '
            'pip install "adgi[native]"'
        )
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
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
