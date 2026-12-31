#!/usr/bin/env python3
"""Isolated CPU benchmark: dense, position-chunked, and streaming-vocabulary CE."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from adgi.chunked_output_loss import chunked_linear_cross_entropy
from adgi.streaming_vocab_cross_entropy import streaming_vocab_cross_entropy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dense", "position-chunked", "streaming"), required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--positions", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--position-chunk-size", type=int, default=32)
    parser.add_argument("--vocab-tile-size", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if min(args.vocab_size, args.positions, args.d_model,
           args.position_chunk_size, args.vocab_tile_size) <= 0:
        parser.error("dimensions and tile sizes must be positive")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be non-negative and repeats positive")

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16,
             "fp16": torch.float16}[args.dtype]
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    hidden = torch.randn(args.positions, args.d_model, dtype=dtype, requires_grad=True)
    weight = torch.randn(args.vocab_size, args.d_model, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, args.vocab_size, (args.positions,), dtype=torch.long)
    targets[::19] = -100
    valid_tokens = int((targets != -100).sum().item())

    def tensor_sha256(tensor: torch.Tensor) -> str:
        raw = bytes(tensor.detach().contiguous().view(torch.uint8).cpu().reshape(-1).tolist())
        return hashlib.sha256(raw).hexdigest()

    input_fingerprints = {
        "hidden_sha256": tensor_sha256(hidden),
        "weight_sha256": tensor_sha256(weight),
        "targets_sha256": tensor_sha256(targets),
    }

    def step() -> tuple[float, float]:
        hidden.grad = None
        weight.grad = None
        started = time.perf_counter()
        if args.mode == "dense":
            loss = F.cross_entropy(F.linear(hidden, weight), targets, ignore_index=-100)
        elif args.mode == "position-chunked":
            loss = chunked_linear_cross_entropy(
                hidden, weight, targets, chunk_size=args.position_chunk_size
            )
        else:
            loss = streaming_vocab_cross_entropy(
                hidden, weight, targets,
                position_chunk=args.position_chunk_size,
                vocab_chunk=args.vocab_tile_size,
            )
        loss.backward()
        elapsed = time.perf_counter() - started
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite loss")
        if not torch.isfinite(hidden.grad).all().item() or not torch.isfinite(weight.grad).all().item():
            raise FloatingPointError("non-finite gradient")
        return elapsed, float(loss.detach().float().item())

    for _ in range(args.warmup):
        step()
    samples = [step() for _ in range(args.repeats)]
    median_seconds = statistics.median(x[0] for x in samples)
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result = {
        "mode": args.mode, "dtype": args.dtype, "device": "cpu",
        "vocab_size": args.vocab_size, "positions": args.positions,
        "d_model": args.d_model, "position_chunk_size": args.position_chunk_size,
        "vocab_tile_size": args.vocab_tile_size if args.mode == "streaming" else None,
        "warmup_steps": args.warmup, "measured_steps": args.repeats,
        "step_seconds": [x[0] for x in samples],
        "median_step_seconds": median_seconds,
        "valid_target_tokens": valid_tokens,
        "valid_target_tokens_per_second": valid_tokens / median_seconds,
        "peak_process_rss_kib": peak_rss_kib,
        "peak_process_rss_mib": peak_rss_kib / 1024.0,
        "final_loss": samples[-1][1], "synthetic_inputs": True,
        "input_fingerprints": input_fingerprints,
        "note": "Isolated process RSS; not CUDA peak memory. Compare matched dimensions and dtype.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Input identity is emitted with each result so separate processes can be paired
# by exact hidden/weight/target tensor bytes, not merely by matching RNG seeds.
