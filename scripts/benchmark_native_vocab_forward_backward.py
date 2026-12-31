"""Measure CPU forward/backward step cost for one ADGI vocabulary size.

This is a systems microbenchmark with synthetic token IDs, not a language-quality
experiment. Run each vocabulary size in a separate process to isolate peak RSS.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model, count_parameters


def run_benchmark(vocab_size: int, batch_size: int, seq_len: int, warmup: int, repeats: int):
    torch.manual_seed(20261231)
    torch.set_num_threads(2)
    config = NativeTransformerConfig(
        vocab_size=vocab_size,
        d_model=128,
        n_layers=12,
        n_heads=4,
        n_kv_heads=2,
        d_ff=352,
        max_seq_len=seq_len,
        dropout=0.0,
        tie_embeddings=True,
    )
    model = build_model(config).cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tokens = torch.randint(4, vocab_size, (batch_size, seq_len), dtype=torch.long)

    def step():
        optimizer.zero_grad(set_to_none=True)
        result = model(tokens, labels=tokens)
        result["loss"].backward()
        optimizer.step()

    for _ in range(warmup):
        step()

    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        step()
        durations.append(time.perf_counter() - started)

    median_seconds = statistics.median(durations)
    target_tokens = batch_size * (seq_len - 1)
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "device": "cpu",
        "precision": "float32",
        "vocab_size": vocab_size,
        "d_model": 128,
        "layers": 12,
        "batch_size": batch_size,
        "sequence_length": seq_len,
        "warmup_steps": warmup,
        "measured_steps": repeats,
        "step_seconds": durations,
        "median_step_seconds": median_seconds,
        "median_target_tokens_per_second": target_tokens / median_seconds,
        "peak_rss_kib": peak_rss_kib,
        "trainable_parameters": count_parameters(model),
        "synthetic_tokens": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.seq_len < 2 or args.warmup < 0 or args.repeats <= 0:
        parser.error("batch-size > 0, seq-len >= 2, warmup >= 0 and repeats > 0 are required")
    print(json.dumps(run_benchmark(args.vocab_size, args.batch_size, args.seq_len, args.warmup, args.repeats), indent=2))


if __name__ == "__main__":
    main()

# Each vocabulary size is benchmarked in an isolated CI matrix job.
