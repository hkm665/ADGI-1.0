#!/usr/bin/env python3
"""Randomized, isolated-process sweep of dense and chunked output loss."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    if any(x <= 0 for x in args.chunk_sizes + args.vocab_sizes):
        parser.error("chunk sizes and vocabulary sizes must be positive")
    if args.warmup < 0 or args.repeats < 3:
        parser.error("warmup must be non-negative and repeats must be at least 3")

    cases = []
    for vocab in args.vocab_sizes:
        cases.append({"mode": "dense", "vocab_size": vocab, "chunk_size": None})
        for chunk_size in args.chunk_sizes:
            cases.append({
                "mode": "chunked",
                "vocab_size": vocab,
                "chunk_size": chunk_size,
            })
    random.Random(args.seed).shuffle(cases)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    dense_losses = {}
    for order_index, case in enumerate(cases):
        mode = case["mode"]
        vocab = case["vocab_size"]
        chunk_size = case["chunk_size"]
        name = f"{mode}-{vocab}" if chunk_size is None else f"{mode}-{vocab}-chunk{chunk_size}"
        output_path = args.output_dir / f"{name}.json"
        command = [
            sys.executable,
            "scripts/benchmark_chunked_output_loss.py",
            "--mode", mode,
            "--vocab-size", str(vocab),
            "--batch-size", str(args.batch_size),
            "--sequence-length", str(args.sequence_length),
            "--d-model", str(args.d_model),
            "--warmup", str(args.warmup),
            "--repeats", str(args.repeats),
            "--seed", str(args.seed),
            "--output", str(output_path),
        ]
        if chunk_size is not None:
            command.extend(["--chunk-size", str(chunk_size)])
        subprocess.run(command, check=True)
        result = json.loads(output_path.read_text(encoding="utf-8"))
        result["order_index"] = order_index
        results.append(result)
        if mode == "dense":
            dense_losses[vocab] = result["final_loss"]
        else:
            reference = dense_losses.get(vocab)
            if reference is None:
                # Dense and chunked cases are randomized; validate after all runs.
                continue
            if abs(result["final_loss"] - reference) > 1e-4:
                raise AssertionError(
                    f"loss mismatch for vocab={vocab}, chunk={chunk_size}: "
                    f"{result['final_loss']} vs dense {reference}"
                )

    for result in results:
        if result["mode"] == "chunked":
            reference = next(
                item["final_loss"] for item in results
                if item["mode"] == "dense" and item["vocab_size"] == result["vocab_size"]
            )
            if abs(result["final_loss"] - reference) > 1e-4:
                raise AssertionError(
                    f"loss mismatch for vocab={result['vocab_size']}, "
                    f"chunk={result['chunk_size']}: {result['final_loss']} vs {reference}"
                )

    summary = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "d_model": args.d_model,
        "warmup_steps": args.warmup,
        "measured_steps": args.repeats,
        "randomized_cases": cases,
        "results": results,
        "loss_tolerance": 1e-4,
        "synthetic_inputs": True,
        "device": "cpu",
        "dtype": "float32",
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "summary_path": str(summary_path),
        "case_count": len(results),
        "all_losses_match_dense": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
