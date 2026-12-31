"""Preliminary CPU microbenchmark for expandable sparse SwiGLU candidates.

This is a kernel-level benchmark only. It does not measure training quality,
complete Transformer throughput, GPU performance, or deployment speed.
"""
from __future__ import annotations

import argparse
import json
import math

import torch
from torch.nn import functional as F
from torch.utils.benchmark import Timer

from adgi.experimental_sparse_ffn import (
    block_sparse_swiglu_residual,
    block_sparse_swiglu_residual_grouped,
)


def dense_masked(residual, ffn_input, gate, up, down, blocks, block_size):
    mask = blocks.repeat_interleave(block_size, dim=-1).to(ffn_input.dtype)
    masked_input = ffn_input * mask
    hidden = F.silu(F.linear(masked_input, gate)) * F.linear(masked_input, up)
    delta = F.linear(hidden, down) * mask
    return residual + delta



def fixed_width_compact(residual, ffn_input, gate, up, down, active_coordinates):
    """Dense compact FFN using one fixed coordinate subset for every position."""
    selected = slice(0, active_coordinates)
    compact_input = ffn_input[..., selected]
    gate_compact = F.linear(compact_input, gate[:, selected])
    up_compact = F.linear(compact_input, up[:, selected])
    hidden = F.silu(gate_compact) * up_compact
    delta = F.linear(hidden, down[selected, :])
    output = residual.clone()
    output[..., selected] = output[..., selected] + delta
    return output


def make_masks(batch, sequence, n_blocks, active_blocks, n_patterns, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    total = batch * sequence
    target_patterns = min(n_patterns, total, math.comb(n_blocks, active_blocks))
    patterns = []
    seen = set()
    while len(patterns) < target_patterns:
        chosen = torch.randperm(n_blocks, generator=generator)[:active_blocks]
        mask = torch.zeros(n_blocks, dtype=torch.bool)
        mask[chosen] = True
        key = tuple(mask.tolist())
        if key not in seen:
            seen.add(key)
            patterns.append(mask)
    assignments = torch.arange(total) % len(patterns)
    return torch.stack(patterns).index_select(0, assignments).reshape(batch, sequence, n_blocks)


def measure(fn, min_run_time):
    measurement = Timer(stmt="fn()", globals={"fn": fn}).blocked_autorange(
        min_run_time=min_run_time
    )
    return {
        "median_ms": measurement.median * 1000.0,
        "iqr_ms": measurement.iqr * 1000.0,
        "number_per_run": measurement.number_per_run,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--ffn-width", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--active-blocks", type=int, default=4)
    parser.add_argument("--pattern-counts", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--min-run-time", type=float, default=0.2)
    args = parser.parse_args()

    if args.width % args.block_size:
        parser.error("--width must be divisible by --block-size")
    n_blocks = args.width // args.block_size
    if not 1 <= args.active_blocks <= n_blocks:
        parser.error("--active-blocks must be between 1 and width // block-size")
    if min(args.batch, args.sequence, args.ffn_width) <= 0:
        parser.error("batch, sequence, and ffn-width must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(20261231)
    shape = (args.batch, args.sequence, args.width)
    residual = torch.randn(shape, dtype=torch.float32)
    ffn_input = torch.randn(shape, dtype=torch.float32)
    # Use fan-in-scaled weights to avoid unrealistic activation magnitudes.
    gate = torch.randn(args.ffn_width, args.width, dtype=torch.float32) / args.width**0.5
    up = torch.randn_like(gate)
    down = torch.randn(args.width, args.ffn_width, dtype=torch.float32) / args.ffn_width**0.5

    for pattern_count in args.pattern_counts:
        if pattern_count <= 0:
            parser.error("pattern counts must be positive")
        blocks = make_masks(
            args.batch, args.sequence, n_blocks, args.active_blocks,
            pattern_count, seed=20261231 + pattern_count,
        )
        actual_unique = torch.unique(blocks.reshape(-1, n_blocks), dim=0).shape[0]
        fns = {
            "dense_masked": lambda: dense_masked(
                residual, ffn_input, gate, up, down, blocks, args.block_size
            ),
            "fixed_width_compact": lambda: fixed_width_compact(
                residual, ffn_input, gate, up, down, args.active_blocks * args.block_size
            ),
            "per_position_sparse": lambda: block_sparse_swiglu_residual(
                residual, ffn_input, gate, up, down, blocks, block_size=args.block_size
            ),
            "grouped_sparse": lambda: block_sparse_swiglu_residual_grouped(
                residual, ffn_input, gate, up, down, blocks, block_size=args.block_size
            ),
        }
        reference = fns["per_position_sparse"]()
        for name, fn in fns.items():
            output = fn()
            if name != "fixed_width_compact":
                torch.testing.assert_close(output, reference, rtol=5e-4, atol=5e-4)
            else:
                assert output.shape == reference.shape and torch.isfinite(output).all()
        forward = {name: measure(fn, args.min_run_time) for name, fn in fns.items()}

        grad_inputs = [x.detach().clone().requires_grad_(True) for x in
                       (residual, ffn_input, gate, up, down)]
        def backward_fn(kind):
            r, x, g, u, d = grad_inputs
            if kind == "dense_masked":
                output = dense_masked(r, x, g, u, d, blocks, args.block_size)
            elif kind == "fixed_width_compact":
                output = fixed_width_compact(
                    r, x, g, u, d, args.active_blocks * args.block_size
                )
            elif kind == "per_position_sparse":
                output = block_sparse_swiglu_residual(
                    r, x, g, u, d, blocks, block_size=args.block_size
                )
            else:
                output = block_sparse_swiglu_residual_grouped(
                    r, x, g, u, d, blocks, block_size=args.block_size
                )
            torch.autograd.grad(output.square().mean(), grad_inputs)

        backward = {
            name: measure(lambda name=name: backward_fn(name), args.min_run_time)
            for name in fns
        }
        active_coordinates = args.active_blocks * args.block_size
        result = {
            "device": "cpu",
            "dtype": "float32",
            "batch": args.batch,
            "sequence": args.sequence,
            "width": args.width,
            "ffn_width": args.ffn_width,
            "block_size": args.block_size,
            "active_coordinates_per_position": active_coordinates,
            "active_fraction": active_coordinates / args.width,
            "requested_pattern_count": pattern_count,
            "actual_unique_pattern_count": actual_unique,
            "fixed_compact_coordinates": active_coordinates,
            "forward": forward,
            "backward": backward,
        }
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
