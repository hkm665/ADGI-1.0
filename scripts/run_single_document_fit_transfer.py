"""Single-document fit and held-out transfer diagnostic for ADGI long-context training."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, time
from pathlib import Path
import torch
from adgi.long_context_causal import LongContextCausalTrainer
from adgi.native_tokenizer_artifact import load_tokenizer_artifact
from adgi.native_transformer import NativeTransformerConfig, build_model

def _read_document(path: str, expected_bytes: int | None = None) -> tuple[bytes, str]:
    raw = Path(path).read_bytes()
    if not raw:
        raise ValueError(f"{path} must not be empty")
    if expected_bytes is not None and len(raw) != expected_bytes:
        raise ValueError(f"{path} must contain exactly {expected_bytes} UTF-8 bytes; got {len(raw)}")
    raw.decode("utf-8", errors="strict")
    return raw, hashlib.sha256(raw).hexdigest()

def _tokenize(tokenizer, raw: bytes) -> list[int]:
    ids = tokenizer.encode(raw.decode("utf-8", errors="strict"), add_bos=True, add_eos=True)
    if len(ids) < 2 or min(ids) < 0 or max(ids) >= tokenizer.vocab_size:
        raise ValueError("tokenizer emitted invalid token IDs")
    return ids

def _evaluate(trainer, ids: list[int], source_bytes: int, device: torch.device) -> dict:
    trainer.eval()
    tensor = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.inference_mode():
        result = trainer(tensor)
    targets = int(result["target_tokens"])
    nats = float(result["lm_loss"].detach().cpu())
    memory = result["memory_state"]
    return {
        "loss_nats_per_token": nats,
        "perplexity": math.exp(min(nats, 80.0)),
        "bits_per_source_byte": nats * targets / math.log(2.0) / max(1, source_bytes),
        "target_tokens": targets,
        "chunks": len(result["chunk_ranges"]),
        "target_coverage_exactly_once": bool(result["target_coverage_exactly_once"]),
        "memory_updates": int(result["memory_updates"]),
        "memory_state_shape": list(memory.shape) if isinstance(memory, torch.Tensor) else None,
        "memory_state_numel": int(memory.numel()) if isinstance(memory, torch.Tensor) else None,
    }

def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-document", required=True)
    p.add_argument("--heldout-document", required=True)
    p.add_argument("--tokenizer-artifact", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--profile", choices=("adgi_48l", "smoke"), default="adgi_48l")
    p.add_argument("--expected-bytes", type=int, default=None,
                   help="optional exact UTF-8 byte count for both documents; normally leave unset")
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--memory-slots", type=int, default=64)
    p.add_argument("--chunk-latents", type=int, default=4)
    p.add_argument("--memory-aux-loss-coefficient", type=float, default=0.05)
    p.add_argument("--gradient-horizon-chunks", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cpu")
    p.add_argument("--revision", default=os.environ.get("GITHUB_SHA", "unknown"))
    p.add_argument("--cpu-threads", type=int, default=0)
    return p

def run_experiment(args) -> dict:
    if args.epochs <= 0 or args.chunk_size <= 1 or args.memory_slots <= 0 or args.gradient_horizon_chunks <= 0:
        raise ValueError("epochs, memory slots and gradient horizon must be positive; chunk size must exceed one")
    if args.expected_bytes is not None and args.expected_bytes <= 0:
        raise ValueError("expected-bytes must be positive when supplied")
    if not math.isfinite(args.memory_aux_loss_coefficient) or args.memory_aux_loss_coefficient < 0:
        raise ValueError("memory-aux-loss-coefficient must be finite and non-negative")
    train_raw, train_sha = _read_document(args.train_document, args.expected_bytes)
    heldout_raw, heldout_sha = _read_document(args.heldout_document, args.expected_bytes)
    if train_sha == heldout_sha:
        raise ValueError("training and held-out documents must be different byte sequences")
    tokenizer, tokenizer_info = load_tokenizer_artifact(args.tokenizer_artifact)
    train_ids, heldout_ids = _tokenize(tokenizer, train_raw), _tokenize(tokenizer, heldout_raw)
    if args.chunk_size > (4096 if args.profile == "adgi_48l" else 128):
        raise ValueError("chunk size exceeds selected profile's bounded sequence length")
    torch.manual_seed(args.seed)
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if args.profile == "adgi_48l":
        config = NativeTransformerConfig.adgi_48l_profile(
            vocab_size=tokenizer.vocab_size, max_seq_len=args.chunk_size, enable_lcsi=True)
    else:
        config = NativeTransformerConfig.adgi_test_profile(
            vocab_size=tokenizer.vocab_size, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=args.chunk_size,
            max_position_embeddings=max(args.chunk_size, len(train_ids), len(heldout_ids)),
            enable_lcsi=True)
    model = build_model(config).to(device)
    trainer = LongContextCausalTrainer(
        model, chunk_size=args.chunk_size, memory_slots=args.memory_slots,
        chunk_latent_count=args.chunk_latents, memory_backend="latent_reducer",
        gradient_horizon_chunks=args.gradient_horizon_chunks,
        memory_aux_loss_coefficient=args.memory_aux_loss_coefficient).to(device)
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    initial_train = _evaluate(trainer, train_ids, len(train_raw), device)
    initial_heldout = _evaluate(trainer, heldout_ids, len(heldout_raw), device)
    history, started = [], time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        trainer.train()
        optimizer.zero_grad(set_to_none=True)
        stream = torch.tensor(train_ids, dtype=torch.long, device=device).unsqueeze(0)
        train_result = trainer.backward_document(stream)
        if not train_result["target_coverage_exactly_once"]:
            raise RuntimeError("training targets were not covered exactly once")
        torch.nn.utils.clip_grad_norm_(trainer.parameters(), args.grad_clip)
        optimizer.step()
        history.append({
            "epoch": epoch,
            "train": _evaluate(trainer, train_ids, len(train_raw), device),
            "heldout": _evaluate(trainer, heldout_ids, len(heldout_raw), device),
            "training_backward_windows": int(train_result["streaming_backward_windows"]),
            "gradient_strategy": train_result["backward_strategy"],
        })
    elapsed = time.perf_counter() - started
    report = {
        "schema": "adgi-single-document-fit-transfer-v1", "status": "MEASURED",
        "profile": args.profile, "model_config": config.to_dict(),
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else (platform.processor() or platform.machine()),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "revision": args.revision,
        },
        "base_model_parameter_count": sum(p.numel() for p in model.parameters()),
        "trainer_total_parameter_count": sum(p.numel() for p in trainer.parameters()),
        "tokenizer_artifact_sha256": tokenizer_info["tokenizer_sha256"],
        "tokenizer_id": tokenizer_info["tokenizer_metadata"]["tokenizer"],
        "train_document": {"bytes": len(train_raw), "sha256": train_sha, "tokens_including_bos_eos": len(train_ids)},
        "heldout_document": {"bytes": len(heldout_raw), "sha256": heldout_sha, "tokens_including_bos_eos": len(heldout_ids)},
        "expected_document_bytes": args.expected_bytes,
        "document_size_policy": "variable; exact byte count enforced only when --expected-bytes is explicitly supplied",
        "chunk_size_tokens": args.chunk_size, "memory_backend": trainer.memory_backend,
        "memory_slots": args.memory_slots, "gradient_horizon_chunks": args.gradient_horizon_chunks,
        "memory_aux_loss_coefficient": args.memory_aux_loss_coefficient,
        "epochs": args.epochs, "initial_train": initial_train, "initial_heldout": initial_heldout,
        "history": history, "elapsed_seconds": elapsed,
        "interpretation": {
            "fit": "Optimization/memorization on one complete ordered training stream.",
            "transfer": "Loss on a distinct document never used for gradient updates.",
            "loss_threshold": "No universal loss<1 gate; compare nats/token and bits/source-byte under the exact tokenizer.",
            "scope": "A one-document fit cannot establish broad language understanding or generalization."
        }
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report

def main():
    args = build_parser().parse_args()
    r = run_experiment(args)
    print(json.dumps({
        "status": r["status"], "base_model_parameter_count": r["base_model_parameter_count"],
        "trainer_total_parameter_count": r["trainer_total_parameter_count"],
        "train_tokens": r["train_document"]["tokens_including_bos_eos"],
        "heldout_tokens": r["heldout_document"]["tokens_including_bos_eos"],
        "initial_train_loss": r["initial_train"]["loss_nats_per_token"],
        "final_train_loss": r["history"][-1]["train"]["loss_nats_per_token"],
        "initial_heldout_loss": r["initial_heldout"]["loss_nats_per_token"],
        "final_heldout_loss": r["history"][-1]["heldout"]["loss_nats_per_token"],
        "elapsed_seconds": r["elapsed_seconds"], "report": args.output
    }, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
