"""Measure saved autograd tensors and allocator peaks for compact router VJPs.

Run on the target CUDA device to obtain peak allocated/reserved deltas. CPU
runs still report saved-tensor bytes and latency, but CUDA peak fields are null.
This is a router+FFN microbenchmark, not a full Transformer profile.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time

import torch

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.experimental_dynamic_capacity_ffn import dense_st_swiglu_residual
from adgi.experimental_compact_dynamic_capacity_ffn import (
    compact_st_swiglu_residual,
    compact_grouped_coordinate_vjp_swiglu_residual,
    compact_router_st_swiglu_residual,
)


METHODS = (
    "dense_st_reference",
    "compact_coordinate_vjp",
    "compact_grouped_coordinate_vjp",
    "compact_probability_vjp",
)


def build_inputs(batch, sequence, width, ffn_width, device, dtype):
    generator = torch.Generator(device="cpu").manual_seed(20261231)
    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype).to(device)
    residual = randn(batch, sequence, width)
    ffn_input = randn(batch, sequence, width)
    gate = randn(ffn_width, width) / width**0.5
    up = randn(ffn_width, width) / width**0.5
    down = randn(width, ffn_width) / ffn_width**0.5
    logits = randn(batch, sequence, 3)
    valid = torch.ones(batch, sequence, dtype=torch.bool, device=device)
    if sequence > 1:
        valid[-1, -1] = False
    return residual, ffn_input, gate, up, down, logits, valid


def run_variant(kind, bases, width, track_saved=False):
    residual_base, input_base, gate_base, up_base, down_base, logits_base, valid = bases
    tensors = [
        value.detach().requires_grad_(True)
        for value in (residual_base, input_base, gate_base, up_base, down_base, logits_base)
    ]
    residual, ffn_input, gate, up, down, logits = tensors
    saved_bytes = [0]

    def pack(tensor):
        saved_bytes[0] += tensor.numel() * tensor.element_size()
        return tensor

    hooks = (
        torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor)
        if track_saved else contextlib.nullcontext()
    )
    with hooks:
        _, hard, st, probabilities = route_capacity_levels(
            logits, valid, representation_width=width
        )
        if kind == "dense_st_reference":
            output = dense_st_swiglu_residual(residual, ffn_input, gate, up, down, st)
        elif kind == "compact_coordinate_vjp":
            output = compact_st_swiglu_residual(
                residual, ffn_input, gate, up, down, hard, st
            )
        elif kind == "compact_grouped_coordinate_vjp":
            output = compact_grouped_coordinate_vjp_swiglu_residual(
                residual, ffn_input, gate, up, down, hard, st
            )
        elif kind == "compact_probability_vjp":
            output = compact_router_st_swiglu_residual(
                residual, ffn_input, gate, up, down, hard, probabilities
            )
        else:
            raise ValueError(f"unknown method: {kind}")
        grads = torch.autograd.grad(
            output.square().mean(), tuple(tensors), allow_unused=False
        )
    return output.detach(), tuple(grad.detach() for grad in grads), saved_bytes[0]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile_variant(kind, bases, width, warmup, iterations, device):
    for _ in range(warmup):
        run_variant(kind, bases, width)
    synchronize(device)

    saved_output, saved_grads, saved_bytes = run_variant(
        kind, bases, width, track_saved=True
    )
    del saved_output, saved_grads
    synchronize(device)

    peak_allocated_delta = None
    peak_reserved_delta = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
        synchronize(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        output, grads, _ = run_variant(kind, bases, width)
        synchronize(device)
        peak_allocated_delta = max(
            0, torch.cuda.max_memory_allocated(device) - baseline_allocated
        )
        peak_reserved_delta = max(
            0, torch.cuda.max_memory_reserved(device) - baseline_reserved
        )
        del output, grads
        synchronize(device)

    timings = []
    for _ in range(iterations):
        start = time.perf_counter()
        output, grads, _ = run_variant(kind, bases, width)
        synchronize(device)
        timings.append((time.perf_counter() - start) * 1000.0)
        del output, grads
    return {
        "median_forward_backward_ms": statistics.median(timings),
        "saved_autograd_tensor_bytes": saved_bytes,
        "peak_allocated_delta_bytes": peak_allocated_delta,
        "peak_reserved_delta_bytes": peak_reserved_delta,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--ffn-width", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.width <= 0 or args.width % 4:
        parser.error("--width must be positive and divisible by four")
    if min(args.batch, args.sequence, args.ffn_width, args.iterations) <= 0:
        parser.error("batch, sequence, ffn-width, and iterations must be positive")
    if args.warmup < 0:
        parser.error("warmup cannot be negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    torch.manual_seed(20261231)
    torch.set_num_threads(1)
    bases = build_inputs(
        args.batch, args.sequence, args.width, args.ffn_width, device, torch.float32
    )

    reference_output, reference_grads, _ = run_variant(
        "dense_st_reference", bases, args.width
    )
    results = {}
    for method in METHODS:
        output, grads, _ = run_variant(method, bases, args.width)
        torch.testing.assert_close(output, reference_output, rtol=2e-5, atol=2e-6)
        for actual, expected in zip(grads, reference_grads):
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
        del output, grads
        results[method] = profile_variant(
            method, bases, args.width, args.warmup, args.iterations, device
        )

    print(json.dumps({
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "dtype": "float32",
        "batch": args.batch,
        "sequence": args.sequence,
        "width": args.width,
        "ffn_width": args.ffn_width,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "valid_positions": int(bases[-1].sum().item()),
        "methods": results,
        "scope": "router + FFN; exact output/gradient checked against dense ST; not full Transformer",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
