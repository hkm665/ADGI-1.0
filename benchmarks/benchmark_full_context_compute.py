"""Sweep full-context chunk batching and model depth on the current machine.

Examples:
  # Exact 600 KiB UTF-8 corpus through the native byte tokenizer, canonical 48-layer baseline:
  python benchmarks/benchmark_full_context_compute.py --device cuda --input-mode utf8_corpus --input-bytes 614400 --layers 48
  # Compare the 48-layer baseline with the experimental 80-layer scale-up:
  python benchmarks/benchmark_full_context_compute.py --device cuda --input-mode utf8_corpus --input-bytes 614400 --layers 48,80
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import statistics
import time
import hashlib

import torch

from adgi.full_context_compute import FullContextComputer
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model, count_parameters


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


def _build_utf8_corpus(byte_count: int) -> tuple[str, bytes]:
    """Create deterministic valid UTF-8 text with an exact source byte length."""
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
        raise ValueError("byte_count must be a positive integer")
    pattern = "ADGI 多轮知识提取：因果记忆、证据来源、时间有效性与长上下文计算。\n".encode("utf-8")
    raw = (pattern * ((byte_count // len(pattern)) + 1))[:byte_count]
    while True:
        try:
            raw.decode("utf-8")
            break
        except UnicodeDecodeError:
            raw = raw[:-1]
    raw += b" " * (byte_count - len(raw))
    return raw.decode("utf-8"), raw


def _coverage_spans(chunk_token_counts: list[int], total_tokens: int) -> list[dict[str, int]]:
    """Build a gap-free, non-overlapping token-span manifest or fail closed."""
    spans = []
    cursor = 0
    for chunk_index, count in enumerate(chunk_token_counts):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise RuntimeError("full-context chunk coverage contains an empty/invalid chunk")
        spans.append({
            "chunk_index": chunk_index,
            "token_start": cursor,
            "token_end_exclusive": cursor + count,
            "token_count": count,
        })
        cursor += count
    if cursor != total_tokens:
        raise RuntimeError(
            f"full-context token coverage mismatch: covered {cursor}, expected {total_tokens}"
        )
    if spans and (spans[0]["token_start"] != 0 or spans[-1]["token_end_exclusive"] != total_tokens):
        raise RuntimeError("full-context token spans do not cover the complete request")
    return spans


def _attach_source_byte_spans(
    spans: list[dict[str, int]], source_byte_count: int,
) -> list[dict[str, int]]:
    """Map byte-token spans back to source bytes, excluding BOS/EOS tokens."""
    if isinstance(source_byte_count, bool) or not isinstance(source_byte_count, int) or source_byte_count <= 0:
        raise ValueError("source_byte_count must be a positive integer")
    mapped = []
    for span in spans:
        item = dict(span)
        item["source_byte_start"] = max(0, item["token_start"] - 1)
        item["source_byte_end_exclusive"] = min(
            source_byte_count, item["token_end_exclusive"] - 1,
        )
        mapped.append(item)
    if not mapped or mapped[0]["source_byte_start"] != 0:
        raise RuntimeError("source byte spans do not start at byte zero")
    if mapped[-1]["source_byte_end_exclusive"] != source_byte_count:
        raise RuntimeError("source byte spans do not cover the complete corpus")
    for previous, current in zip(mapped, mapped[1:]):
        if previous["source_byte_end_exclusive"] != current["source_byte_start"]:
            raise RuntimeError("source byte spans contain a gap or overlap")
    if sum(
        item["source_byte_end_exclusive"] - item["source_byte_start"]
        for item in mapped
    ) != source_byte_count:
        raise RuntimeError("source byte coverage count does not match the corpus")
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--mode", default="inference", choices=("inference", "training"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--tokens", type=int, default=8192,
                        help="token count for synthetic_random input mode")
    parser.add_argument("--input-mode", choices=("synthetic_random", "utf8_corpus"),
                        default="synthetic_random",
                        help="utf8_corpus measures an exact UTF-8 byte corpus using the native byte tokenizer")
    parser.add_argument("--input-bytes", type=int, default=614400,
                        help="source corpus size in UTF-8 bytes for --input-mode utf8_corpus (default: 600 KiB)")
    parser.add_argument("--seed", type=int, default=17,
                        help="deterministic seed for synthetic token IDs and model initialization")
    parser.add_argument("--layers", type=_ints, default=[48, 80],
                        help="48 is the canonical baseline; 80 is an experimental scale-up")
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

    if args.tokens <= 0 or args.input_bytes <= 0 or args.warmup < 0 or args.repeats <= 0 or args.seed < 0:
        parser.error("tokens/input-bytes/repeats must be positive, warmup and seed must be non-negative")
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
    tokenizer = ByteTokenizer()
    source_byte_count = None
    source_sha256 = None
    document_count = 0
    if args.input_mode == "utf8_corpus":
        corpus_text, raw = _build_utf8_corpus(args.input_bytes)
        source_byte_count = len(raw)
        source_sha256 = hashlib.sha256(raw).hexdigest()
        encoded = tokenizer.encode(corpus_text, add_bos=True, add_eos=True)
        token_ids = torch.tensor([encoded], dtype=torch.long, device=device)
        document_count = 1
    else:
        token_ids = torch.randint(4, 260, (1, args.tokens), device=device)
    input_token_count = int(token_ids.shape[1])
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
        profile_factory = (
            NativeTransformerConfig.adgi_48l_profile if layers <= 48
            else NativeTransformerConfig.adgi_80l_profile
        )
        architecture_profile = (
            "adgi_48l_baseline" if layers == 48
            else "adgi_80l_experimental" if layers == 80
            else "custom_depth_experiment"
        )
        config = profile_factory(
            n_layers=layers, d_model=args.d_model, d_ff=args.d_ff,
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
            chunk_token_counts = [int(x) for x in last["chunk_token_counts"][0].tolist()]
            coverage_spans = _coverage_spans(chunk_token_counts, input_token_count)
            if source_byte_count is not None:
                coverage_spans = _attach_source_byte_spans(
                    coverage_spans, source_byte_count,
                )
            row = {
                "mode": args.mode,
                "benchmark_kind": "execution_only",
                "input_kind": args.input_mode,
                "architecture_profile": architecture_profile,
                "seed": args.seed,
                "quality_validation": False,
                "source_byte_count": source_byte_count,
                "source_sha256": source_sha256,
                "document_count": document_count,
                "tokenizer": getattr(tokenizer, "tokenizer_id", "adgi-utf8-byte-tokenizer-v1") if args.input_mode == "utf8_corpus" else None,
                "benchmark_objective": "context_latent_l2_proxy" if args.mode == "training" else "forward_only",
                "gradient_checkpointing": args.gradient_checkpointing if args.mode == "training" else False,
                "layers": layers,
                "d_model": args.d_model,
                "dtype": str(dtype),
                "tokens": input_token_count,
                "chunk_size": chunk_size,
                "chunk_batch_size": chunk_batch_size,
                "chunk_latent_count": chunk_latent_count,
                "exchange_interval": exchange_interval,
                "exchange_count": int(last.get("exchange_count", 0)),
                "chunks": int(last["processed_chunks"][0].item()),
                "processed_tokens": int(last["processed_tokens"][0].item()),
                "chunk_token_counts": chunk_token_counts,
                "coverage_spans": coverage_spans,
                "coverage_complete": int(last["processed_tokens"][0].item()) == input_token_count,
                "executed_token_layer_evaluations": int(last["executed_token_layer_evaluations"][0].item()),
                "parameters": count_parameters(model),
                "mean_seconds": mean_seconds,
                "p50_seconds": median_seconds,
                "p95_seconds": p95_seconds,
                "mean_tokens_per_second": input_token_count / mean_seconds,
                "median_tokens_per_second": input_token_count / median_seconds,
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
                "benchmark_kind": "execution_only",
                "input_kind": args.input_mode,
                "architecture_profile": architecture_profile,
                "seed": args.seed,
                "quality_validation": False,
                "source_byte_count": source_byte_count,
                "source_sha256": source_sha256,
                "document_count": document_count,
                "tokenizer": getattr(tokenizer, "tokenizer_id", "adgi-utf8-byte-tokenizer-v1") if args.input_mode == "utf8_corpus" else None,
                "layers": layers, "d_model": args.d_model, "dtype": str(dtype),
                "tokens": input_token_count, "chunk_size": chunk_size,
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
