"""Benchmark the actual three-level prefix-capacity FFN across hidden windows.

Runs exact output/gradient parity against a dense straight-through reference,
then measures forward+backward latency for each hidden chunk size. Supports
CPU CI and CUDA workers; this is a kernel microbenchmark, not a full-model
throughput claim.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.hidden_window_sparse_ffn import hidden_window_sparse_swiglu_residual


def _make_inputs(device, dtype, batch, sequence, width, hidden, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (batch, sequence, width)
    values = [
        torch.randn(shape, generator=generator, dtype=dtype),
        torch.randn(shape, generator=generator, dtype=dtype),
        torch.randn((batch, sequence, 3), generator=generator, dtype=dtype),
        torch.randn((hidden, width), generator=generator, dtype=dtype) / width**0.5,
        torch.randn((hidden, width), generator=generator, dtype=dtype) / width**0.5,
        torch.randn((width, hidden), generator=generator, dtype=dtype) / hidden**0.5,
    ]
    return [value.to(device).detach().requires_grad_(True) for value in values]


def _forward_backward(values, chunk_size, valid, dense=False):
    residual, x, logits, gate, up, down = values
    _, hard, st, probabilities = route_capacity_levels(
        logits, valid, representation_width=x.shape[-1]
    )
    if dense:
        masked = x * st
        hidden = F.silu(F.linear(masked, gate)) * F.linear(masked, up)
        output = residual + st * F.linear(hidden, down)
    else:
        output = hidden_window_sparse_swiglu_residual(
            residual, x, gate, up, down, hard, probabilities,
            hidden_chunk_size=chunk_size,
        )
    loss = output.float().square().mean()
    grads = torch.autograd.grad(loss, values)
    return output, grads


def _assert_parity(actual, expected):
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-5)
    for got, want in zip(actual[1], expected[1]):
        torch.testing.assert_close(got, want, rtol=5e-5, atol=5e-5)


def _measure(fn, device, warmup, iterations):
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(iterations):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    result = {
        "median_forward_backward_ms": statistics.median(samples),
        "mean_forward_backward_ms": statistics.mean(samples),
    }
    if device.type == "cuda":
        result["peak_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)
        result["peak_reserved_mb"] = torch.cuda.max_memory_reserved(device) / (1024**2)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--ffn-width", type=int, default=256)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=(16, 32, 64, 128, 256))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20270102)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if args.width % 4:
        parser.error("--width must be divisible by four")
    if min(args.batch, args.sequence, args.width, args.ffn_width, args.iterations) <= 0:
        parser.error("dimensions and iterations must be positive")
    if args.warmup < 0 or any(size <= 0 for size in args.chunk_sizes):
        parser.error("warmup must be nonnegative and chunk sizes positive")

    torch.manual_seed(args.seed)
    dtype = torch.float32
    valid = torch.ones((args.batch, args.sequence), dtype=torch.bool, device=device)
    base = _make_inputs(
        device, dtype, args.batch, args.sequence, args.width, args.ffn_width, args.seed
    )
    reference = _forward_backward(base, args.chunk_sizes[0], valid, dense=True)

    results = []
    for chunk_size in sorted(set(args.chunk_sizes)):
        values = [value.detach().clone().requires_grad_(True) for value in base]
        parity = _forward_backward(values, chunk_size, valid, dense=False)
        _assert_parity(parity, reference)
        # Rebuild the graph on each timing iteration; no optimizer state or
        # stale gradients are carried between measurements.
        timing_values = [value.detach().clone().requires_grad_(True) for value in base]
        timing = _measure(
            lambda: _forward_backward(timing_values, chunk_size, valid, dense=False),
            device, args.warmup, args.iterations,
        )
        results.append({"hidden_chunk_size": chunk_size, **timing, "parity": "passed"})

    print(json.dumps({
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "shape": {
            "batch": args.batch, "sequence": args.sequence,
            "representation_width": args.width, "ffn_hidden_width": args.ffn_width,
        },
        "results": results,
        "scope": "three-level prefix-capacity FFN forward/backward; not full Transformer throughput",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
