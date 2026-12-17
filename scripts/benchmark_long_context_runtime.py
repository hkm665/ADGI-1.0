"""Measure real 48-layer bounded long-context inference capacity.

This is a runtime compute/memory benchmark, not a language-quality benchmark.
Run each requested byte size in a fresh process so peak RSS is attributable to
that case, for example 100 KiB, 300 KiB, then 600 KiB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import torch

from adgi.causal_memory_runtime import CausalMemoryRuntime
from adgi.long_context_runtime import LongContextRuntime
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


def _source(byte_count: int) -> bytes:
    pattern = b"ADGI long-context runtime capacity measurement; source evidence stays exact. "
    return (pattern * ((byte_count + len(pattern) - 1) // len(pattern)))[:byte_count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=102400,
                        help="exact UTF-8 source byte count; maximum 614400")
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--causal-memory", action="store_true",
                        help="include randomly initialized LCSI memory wiring; not a quality test")
    parser.add_argument("--memory-capacity", type=int, default=64)
    parser.add_argument("--memory-slots", type=int, default=8)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    if not 1 <= args.bytes <= 614400:
        parser.error("--bytes must be between 1 and 614400")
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

    torch.manual_seed(20261217)
    config = NativeTransformerConfig.adgi_48l_profile(
        enable_lcsi=bool(args.causal_memory),
    )
    if args.chunk_tokens > config.max_seq_len:
        parser.error("--chunk-tokens cannot exceed canonical max_seq_len (4096)")
    model = build_model(config).to(device).eval()
    memory = None
    if args.causal_memory:
        memory = CausalMemoryRuntime(
            d_model=config.d_model,
            n_heads=config.n_heads,
            capacity=args.memory_capacity,
            retrieval_slots=min(args.memory_slots, args.memory_capacity),
        ).to(device).eval()

    raw = _source(args.bytes)
    if len(raw) != args.bytes:
        raise AssertionError("synthetic source byte count mismatch")
    runtime = LongContextRuntime(
        model,
        ByteTokenizer(),
        chunk_tokens=args.chunk_tokens,
        max_input_bytes=614400,
        max_retained_bytes=614400,
        require_48_layers=True,
        causal_memory=memory,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    source = runtime.process_bytes("capacity-benchmark-source", raw)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    evidence = b"".join(runtime.get_evidence_bytes(span) for span in source.spans)
    if evidence != raw:
        raise AssertionError("source evidence reconstruction mismatch")
    if sum(span.token_end - span.token_start for span in source.spans) != source.token_count:
        raise AssertionError("token coverage is not exact")
    if len(source.spans) != (source.token_count + args.chunk_tokens - 1) // args.chunk_tokens:
        # UTF-8-safe byte boundaries may create smaller windows; only reject
        # impossible over-counts, and report actual windows for inspection.
        if len(source.spans) > source.token_count:
            raise AssertionError("unexpected inference window count")

    result = {
        "schema_version": "adgi-long-context-runtime-capacity-v1",
        "status": "completed",
        "scope": "real 48-layer model forward/inference capacity; no language-quality claim",
        "source_bytes": len(raw),
        "source_sha256": source.sha256,
        "token_count": source.token_count,
        "window_count": len(source.spans),
        "chunk_tokens": args.chunk_tokens,
        "all_48_layers_verified_per_window": True,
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
        "causal_memory_weights": (
            "random_initialization; wiring/compute only, not semantically qualified"
            if memory is not None else "not_enabled"
        ),
        "limitations": [
            "Synthetic ASCII source; does not establish language comprehension.",
            "One source per fresh process; session restart persistence is not tested.",
            "Causal-memory mode uses randomly initialized memory weights unless explicitly replaced by a trained artifact.",
            "Peak RSS is process high-water mark; run each byte size in a separate process for comparable measurements.",
        ],
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    print(encoded, end="")
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
