"""Sweep full-context chunk batching and model depth on the current machine.

Example:
  python benchmarks/benchmark_full_context_compute.py --device cuda --tokens 614400
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import statistics
import time

import torch

from adgi.full_context_compute import FullContextComputer
from adgi.native_transformer import NativeTransformerConfig, build_model, count_parameters


def _ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def _nonnegative_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated non-negative integers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--mode", default="inference", choices=("inference", "training"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=17,
                        help="deterministic seed for synthetic token IDs and model initialization")
    parser.add_argument("--layers", type=_ints, default=[48], help="physical layer count is fixed at 48; adaptive execution depth is not implemented")
    parser.add_argument("--chunk-sizes", type=_ints, default=[1024, 2048])
    parser.add_argument("--chunk-batch-sizes", type=_ints, default=[2, 4])
    parser.add_argument("--exchange-intervals", type=_nonnegative_ints, default=[0, 4, 8],
                        help="0 disables periodic exchange; positive values exchange every N layers")
    parser.add_argument("--chunk-latent-counts", type=_ints, default=[4])
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--d-ff", type=int, default=704)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="enable activation checkpointing in training mode")
    args = parser.parse_args()

    if any(layers != 48 for layers in args.layers):
        parser.error("physical model architecture is fixed at 48 layers; use --layers 48")
    if args.tokens <= 0 or args.warmup < 0 or args.repeats <= 0 or args.seed < 0:
        parser.error("tokens/repeats must be positive, warmup and seed must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    if args.dtype == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if device.type == "cuda" else torch.float32
        )
    else:
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    if device.type == "cpu" and dtype != torch.float32:
        parser.error("CPU benchmark currently uses float32; select --dtype float32")

    if args.mode == "training" and dtype == torch.float16:
        parser.error("training benchmark does not use GradScaler; select bfloat16 or float32")

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    token_ids = torch.randint(4, 260, (1, args.tokens), device=device)
    results = []
    for layers, chunk_size, chunk_batch_size, chunk_latent_count, exchange_interval in itertools.product(
        args.layers, args.chunk_sizes, args.chunk_batch_sizes,
        args.chunk_latent_counts, args.exchange_intervals,
    ):
        if exchange_interval > layers:
            parser.error("exchange interval cannot exceed the selected layer count")
        if chunk_size > 4096:
            parser.error("chunk size cannot exceed this benchmark profile's 4096-token active window")
        # Reinitialize every configuration from the same seed so architecture
        # comparisons do not accidentally inherit RNG state from prior sweeps.
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        config = NativeTransformerConfig.adgi_48l_profile(
            d_model=args.d_model, d_ff=args.d_ff,
            max_seq_len=4096, enable_lcsi=True,
        )
        model = build_model(config).to(device=device, dtype=dtype).eval()
        computer = FullContextComputer(
            model, chunk_size=chunk_size, chunk_batch_size=chunk_batch_size,
            chunk_latent_count=chunk_latent_count,
            gradient_checkpointing=args.gradient_checkpointing,
            exchange_interval=exchange_interval,
        ).to(device=device, dtype=dtype)
        if args.mode == "inference":
            computer.eval()
            model.eval()
            optimizer = None
        else:
            computer.train()
            model.train()
            optimizer = torch.optim.AdamW(computer.parameters(), lr=1e-4)

        def run_once():
            if optimizer is None:
                with torch.inference_mode():
                    return computer(token_ids)
            optimizer.zero_grad(set_to_none=True)
            output = computer(token_ids)
            loss = output["cognitive_state_vectors"].float().square().mean()
            loss.backward()
            optimizer.step()
            output["benchmark_loss"] = loss.detach()
            return output

        try:
            for _ in range(args.warmup):
                run_once()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            elapsed = []
            last = None
            for _ in range(args.repeats):
                start = time.perf_counter()
                last = run_once()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed.append(time.perf_counter() - start)
            mean_seconds = statistics.mean(elapsed)
            median_seconds = statistics.median(elapsed)
            ordered = sorted(elapsed)
            p95_index = 0.95 * (len(ordered) - 1)
            lower = int(p95_index)
            upper = min(lower + 1, len(ordered) - 1)
            p95_seconds = ordered[lower] + (ordered[upper] - ordered[lower]) * (p95_index - lower)
            peak_memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
            row = {
                "mode": args.mode,
                "benchmark_kind": "synthetic_execution_only",
                "input_kind": "synthetic_random_token_ids",
                "seed": args.seed,
                "quality_validation": False,
                "benchmark_objective": "context_latent_l2_proxy" if args.mode == "training" else "forward_only",
                "gradient_checkpointing": args.gradient_checkpointing if args.mode == "training" else False,
                "layers": layers,
                "d_model": args.d_model,
                "dtype": str(dtype),
                "tokens": args.tokens,
                "chunk_size": chunk_size,
                "chunk_batch_size": chunk_batch_size,
                "chunk_latent_count": chunk_latent_count,
                "exchange_interval": exchange_interval,
                "exchange_count": int(last.get("exchange_count", 0)),
                "chunks": int(last["processed_chunks"][0].item()),
                # Count the complete optimized system: FullContextComputer owns
                # trainable latent/fusion/reducer parameters in addition to
                # the wrapped Transformer. Reporting only model parameters
                # understates the actual architecture being benchmarked.
                "parameters": count_parameters(computer),
                "model_parameters": count_parameters(model),
                "full_context_parameters": (
                    count_parameters(computer) - count_parameters(model)
                ),
                "mean_seconds": mean_seconds,
                "p50_seconds": median_seconds,
                "p95_seconds": p95_seconds,
                "mean_tokens_per_second": args.tokens / mean_seconds,
                "median_tokens_per_second": args.tokens / median_seconds,
                "peak_cuda_bytes": peak_memory,
                "peak_cuda_reserved_bytes": peak_reserved,
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                "device_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
                "torch_version": torch.__version__,
                "cuda_runtime_version": torch.version.cuda,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "attention_backend_policy": "PyTorch SDPA automatic dispatch; selected kernel not introspected",
                "warmup_iterations": args.warmup,
                "timed_repetitions": args.repeats,
            }
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            row = {
                "mode": args.mode,
                "benchmark_kind": "synthetic_execution_only",
                "input_kind": "synthetic_random_token_ids",
                "seed": args.seed,
                "quality_validation": False,
                "layers": layers, "d_model": args.d_model, "dtype": str(dtype),
                "tokens": args.tokens, "chunk_size": chunk_size,
                "chunk_batch_size": chunk_batch_size,
                "chunk_latent_count": chunk_latent_count,
                "exchange_interval": exchange_interval, "device": str(device),
                "oom": True,
            }
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        del computer, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    successful = [row for row in results if not row.get("oom")]
    if successful:
        best = max(successful, key=lambda row: row["mean_tokens_per_second"])
        print(json.dumps({"best_tokens_per_second": best}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
