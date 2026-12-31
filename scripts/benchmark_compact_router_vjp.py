"""CPU microbenchmark for exact compact router-gradient representations.

Compares the dense ST reference, compact FFN with coordinate-mask VJP, and
compact FFN with direct three-probability VJP. Includes router construction in
each timed call. This is not a GPU or end-to-end Transformer benchmark.
"""
from __future__ import annotations

import argparse
import json

import torch
from torch.utils.benchmark import Timer

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.experimental_dynamic_capacity_ffn import dense_st_swiglu_residual
from adgi.experimental_compact_dynamic_capacity_ffn import (
    compact_st_swiglu_residual,
    compact_router_st_swiglu_residual,
    compact_grouped_coordinate_vjp_swiglu_residual,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--ffn-width", type=int, default=128)
    parser.add_argument("--min-run-time", type=float, default=0.05)
    args = parser.parse_args()
    if args.width <= 0 or args.width % 4:
        parser.error("--width must be positive and divisible by four")
    if min(args.batch, args.sequence, args.ffn_width) <= 0:
        parser.error("batch, sequence, and ffn-width must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(20261231)
    shape = (args.batch, args.sequence, args.width)
    residual_base = torch.randn(shape, dtype=torch.float32)
    input_base = torch.randn(shape, dtype=torch.float32)
    gate_base = torch.randn(args.ffn_width, args.width, dtype=torch.float32) / args.width**0.5
    up_base = torch.randn_like(gate_base)
    down_base = torch.randn(args.width, args.ffn_width, dtype=torch.float32) / args.ffn_width**0.5
    logits_base = torch.randn(args.batch, args.sequence, 3, dtype=torch.float32)
    valid = torch.ones(args.batch, args.sequence, dtype=torch.bool)
    if args.sequence >= 2:
        valid[-1, -1] = False

    def make_case(kind, backward):
        def run():
            residual = residual_base.detach().requires_grad_(True)
            x = input_base.detach().requires_grad_(True)
            gate = gate_base.detach().requires_grad_(True)
            up = up_base.detach().requires_grad_(True)
            down = down_base.detach().requires_grad_(True)
            logits = logits_base.detach().requires_grad_(True)
            _, hard, st, probabilities = route_capacity_levels(
                logits, valid, representation_width=args.width
            )
            if kind == "dense_st_reference":
                output = dense_st_swiglu_residual(residual, x, gate, up, down, st)
            elif kind == "compact_coordinate_vjp":
                output = compact_st_swiglu_residual(
                    residual, x, gate, up, down, hard, st
                )
            elif kind == "compact_grouped_coordinate_vjp":
                output = compact_grouped_coordinate_vjp_swiglu_residual(
                    residual, x, gate, up, down, hard, st
                )
            else:
                output = compact_router_st_swiglu_residual(
                    residual, x, gate, up, down, hard, probabilities
                )
            if backward:
                torch.autograd.grad(
                    output.square().mean(),
                    (residual, x, gate, up, down, logits),
                )
            return output
        return run

    methods = (
        "dense_st_reference",
        "compact_coordinate_vjp",
        "compact_grouped_coordinate_vjp",
        "compact_probability_vjp",
    )
    results = {}
    for method in methods:
        results[method] = {
            "forward": Timer(
                stmt="fn()", globals={"fn": make_case(method, False)}
            ).blocked_autorange(min_run_time=args.min_run_time).median * 1000.0,
            "forward_backward": Timer(
                stmt="fn()", globals={"fn": make_case(method, True)}
            ).blocked_autorange(min_run_time=args.min_run_time).median * 1000.0,
        }
    print(json.dumps({
        "device": "cpu",
        "dtype": "float32",
        "batch": args.batch,
        "sequence": args.sequence,
        "width": args.width,
        "ffn_width": args.ffn_width,
        "valid_positions": int(valid.sum().item()),
        "methods_median_ms": results,
        "scope": "router + FFN microbenchmark; not GPU or full Transformer",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
