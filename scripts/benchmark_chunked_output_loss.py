#!/usr/bin/env python3
"""Compare dense and recomputed-chunk output loss on identical synthetic tensors."""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adgi.chunked_output_loss import chunked_linear_cross_entropy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dense", "chunked"), required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if min(args.vocab_size, args.batch_size, args.sequence_length, args.d_model) <= 0:
        parser.error("model dimensions must be positive")
    if args.sequence_length < 2 or args.chunk_size <= 0 or args.repeats <= 0 or args.warmup < 0:
        parser.error("sequence length must be >=2; chunk size/repeats positive; warmup non-negative")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    positions = args.batch_size * (args.sequence_length - 1)
    hidden = torch.randn(positions, args.d_model, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(args.vocab_size, args.d_model, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, args.vocab_size, (positions,), dtype=torch.long)
    targets[::19] = -100
    valid_tokens = int((targets != -100).sum().item())

    def step() -> tuple[float, float]:
        hidden.grad = None
        weight.grad = None
        started = time.perf_counter()
        if args.mode == "dense":
            loss = F.cross_entropy(F.linear(hidden, weight), targets, ignore_index=-100)
        else:
            loss = chunked_linear_cross_entropy(
                hidden, weight, targets, chunk_size=args.chunk_size
            )
        loss.backward()
        elapsed = time.perf_counter() - started
        if not torch.isfinite(loss).item():
            raise FloatingPointError("benchmark loss is non-finite")
        return elapsed, float(loss.detach().item())

    for _ in range(args.warmup):
        step()
    measurements = [step() for _ in range(args.repeats)]
    durations = [item[0] for item in measurements]
    median_seconds = statistics.median(durations)
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result = {
        "mode": args.mode,
        "vocab_size": args.vocab_size,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "d_model": args.d_model,
        "positions": positions,
        "valid_target_tokens": valid_tokens,
        "chunk_size": args.chunk_size if args.mode == "chunked" else None,
        "dtype": "float32",
        "device": "cpu",
        "warmup_steps": args.warmup,
        "measured_steps": args.repeats,
        "step_seconds": durations,
        "median_step_seconds": median_seconds,
        "valid_target_tokens_per_second": valid_tokens / median_seconds,
        "peak_process_rss_kib": peak_rss_kib,
        "peak_process_rss_mib": peak_rss_kib / 1024.0,
        "final_loss": measurements[-1][1],
        "synthetic_inputs": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
