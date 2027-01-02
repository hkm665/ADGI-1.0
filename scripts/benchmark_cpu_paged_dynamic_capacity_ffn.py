"""Compare GPU-resident dense FFN with CPU-master paged sparse FFN.

Run on a CUDA host:
  PYTHONPATH=. python scripts/benchmark_cpu_paged_dynamic_capacity_ffn.py

This benchmark measures full forward/backward/AdamW steps and reports GPU
peak allocated/reserved memory, CPU master/optimizer tensor bytes, estimated
host-to-device weight traffic, and step latency. It does not claim that CPU
paging is faster; use the measurements to identify the memory/throughput trade.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.cpu_paged_dynamic_capacity_ffn import cpu_paged_dynamic_capacity_swiglu_residual


def _sync():
    torch.cuda.synchronize()


def _make_cpu_master(source: torch.Tensor, pinned: bool) -> torch.Tensor:
    result = torch.empty(
        source.shape, dtype=source.dtype, device="cpu", pin_memory=pinned
    )
    with torch.no_grad():
        result.copy_(source.detach(), non_blocking=False)
    return result.requires_grad_(True)


def _dense_step(residual, x, wg, wu, wd, st, optimizer):
    optimizer.zero_grad(set_to_none=True)
    gate = F.linear(x * st, wg)
    up = F.linear(x * st, wu)
    delta = F.linear(F.silu(gate) * up, wd)
    loss = (residual + st * delta).float().square().mean()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def _paged_step(residual, x, wg, wu, wd, hard, probabilities, optimizer, chunk):
    optimizer.zero_grad(set_to_none=True)
    output = cpu_paged_dynamic_capacity_swiglu_residual(
        residual, x, wg, wu, wd, hard, probabilities,
        hidden_chunk_size=chunk,
    )
    loss = output.float().square().mean()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def _measure(label, step, optimizer, warmup, iterations):
    for _ in range(warmup):
        step()
    _sync()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(iterations):
        _sync()
        start = time.perf_counter()
        step()
        _sync()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "mode": label,
        "median_step_ms": statistics.median(samples),
        "mean_step_ms": statistics.mean(samples),
        "gpu_peak_allocated_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "gpu_peak_reserved_mb": torch.cuda.max_memory_reserved() / (1024 ** 2),
    }


def _estimated_paging_bytes(hard, width, hidden, chunk, dtype_bytes, router_grad):
    counts = hard.reshape(-1, width).sum(dim=-1)
    support = 3 * width // 4
    total_elements = 0
    for active_width in (width // 4, width // 2, support):
        rows = int((counts == active_width).sum().item())
        if not rows:
            continue
        for h0 in range(0, hidden, chunk):
            h = min(chunk, hidden - h0)
            total_elements += 2 * h * active_width + active_width * h
            if router_grad:
                total_elements += 2 * h * support + support * h
    return total_elements * dtype_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=64)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--ffn-width", type=int, default=2048)
    parser.add_argument("--hidden-chunk-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--pin-memory", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this script on a CUDA-enabled Get Hope worker.")
    if args.width % 4:
        raise SystemExit("--width must be divisible by four")
    if min(args.batch, args.sequence, args.width, args.ffn_width,
           args.hidden_chunk_size, args.iterations) <= 0 or args.warmup < 0:
        raise SystemExit("dimensions/iterations must be positive and warmup nonnegative")

    torch.manual_seed(20270102)
    device = torch.device("cuda")
    dtype = torch.float32
    shape = (args.batch, args.sequence, args.width)
    residual = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    logits = torch.randn(args.batch, args.sequence, 3, device=device, dtype=dtype, requires_grad=True)
    valid = torch.ones(args.batch, args.sequence, device=device, dtype=torch.bool)
    _, hard, st, probabilities = route_capacity_levels(
        logits, valid, representation_width=args.width
    )
    hard = hard.detach()
    probabilities.retain_grad()

    wg0 = torch.randn(args.ffn_width, args.width, dtype=dtype)
    wu0 = torch.randn(args.ffn_width, args.width, dtype=dtype)
    wd0 = torch.randn(args.width, args.ffn_width, dtype=dtype)
    dense_weights = [p.to(device).detach().requires_grad_(True) for p in (wg0, wu0, wd0)]
    dense_opt = torch.optim.AdamW(dense_weights, lr=1e-4)

    paged_weights = [
        _make_cpu_master(p, args.pin_memory) for p in (wg0, wu0, wd0)
    ]
    paged_opt = torch.optim.AdamW(paged_weights, lr=1e-4)

    # Keep common activations fixed; compare the two FFN execution strategies.
    dense = _measure(
        "gpu_dense",
        lambda: _dense_step(residual, x, *dense_weights, st, dense_opt),
        dense_opt, args.warmup, args.iterations,
    )
    paged = _measure(
        "cpu_master_paged_sparse",
        lambda: _paged_step(
            residual, x, *paged_weights, hard, probabilities,
            paged_opt, args.hidden_chunk_size,
        ),
        paged_opt, args.warmup, args.iterations,
    )
    paged["cpu_master_parameter_mb"] = sum(p.numel() * p.element_size() for p in paged_weights) / (1024 ** 2)
    paged["cpu_optimizer_state_mb"] = sum(
        value.numel() * value.element_size()
        for state in paged_opt.state.values()
        for value in state.values() if isinstance(value, torch.Tensor)
    ) / (1024 ** 2)
    paged["estimated_h2d_weight_bytes_per_step"] = _estimated_paging_bytes(
        hard, args.width, args.ffn_width, args.hidden_chunk_size,
        torch.tensor([], dtype=dtype).element_size(), probabilities.requires_grad,
    )
    print(json.dumps({
        "device": torch.cuda.get_device_name(device),
        "shape": vars(args),
        "dense": dense,
        "paged": paged,
        "interpretation": "Compare peak GPU memory and step latency; CPU paging may reduce VRAM while increasing transfer latency.",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
