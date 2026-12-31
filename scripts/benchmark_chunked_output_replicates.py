#!/usr/bin/env python3
"""Repeat randomized chunked-output sweeps across independent seeds."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 2718, 31415])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be non-empty and unique")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for seed in args.seeds:
        seed_dir = args.output_dir / f"seed-{seed}"
        command = [
            sys.executable, "scripts/benchmark_chunked_output_sweep.py",
            "--output-dir", str(seed_dir),
            "--batch-size", str(args.batch_size),
            "--sequence-length", str(args.sequence_length),
            "--d-model", str(args.d_model),
            "--warmup", str(args.warmup),
            "--repeats", str(args.repeats),
            "--seed", str(seed),
            "--chunk-sizes", *map(str, args.chunk_sizes),
            "--vocab-sizes", *map(str, args.vocab_sizes),
        ]
        subprocess.run(command, check=True)
        summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
        for result in summary["results"]:
            all_results.append({**result, "seed": seed})

    grouped = {}
    for result in all_results:
        key = (result["vocab_size"], result["mode"], result["chunk_size"])
        grouped.setdefault(key, []).append(result)

    aggregate = []
    for (vocab, mode, chunk), rows in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or 0)
    ):
        aggregate.append({
            "vocab_size": vocab,
            "mode": mode,
            "chunk_size": chunk,
            "replicates": len(rows),
            "median_of_median_step_seconds": statistics.median(
                row["median_step_seconds"] for row in rows
            ),
            "median_peak_process_rss_mib": statistics.median(
                row["peak_process_rss_mib"] for row in rows
            ),
            "median_valid_target_tokens_per_second": statistics.median(
                row["valid_target_tokens_per_second"] for row in rows
            ),
            "step_seconds_by_seed": {
                str(row["seed"]): row["median_step_seconds"] for row in rows
            },
            "rss_mib_by_seed": {
                str(row["seed"]): row["peak_process_rss_mib"] for row in rows
            },
        })

    for seed in args.seeds:
        seed_results = [row for row in all_results if row["seed"] == seed]
        for result in seed_results:
            if result["mode"] != "chunked":
                continue
            dense = next(
                row for row in seed_results
                if row["mode"] == "dense" and row["vocab_size"] == result["vocab_size"]
            )
            if abs(result["final_loss"] - dense["final_loss"]) > 1e-4:
                raise AssertionError(
                    f"loss mismatch at seed={seed}, vocab={result['vocab_size']}, "
                    f"chunk={result['chunk_size']}"
                )

    output = {
        "seeds": args.seeds,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "d_model": args.d_model,
        "warmup_steps": args.warmup,
        "measured_steps_per_case": args.repeats,
        "replicate_count": len(args.seeds),
        "case_count_per_seed": len(args.vocab_sizes) * (1 + len(args.chunk_sizes)),
        "raw_results": all_results,
        "aggregates": aggregate,
        "loss_tolerance": 1e-4,
        "synthetic_inputs": True,
        "device": "cpu",
        "dtype": "float32",
    }
    out = args.output_dir / "replicated-summary.json"
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "summary_path": str(out),
        "replicates": len(args.seeds),
        "total_cases": len(all_results),
        "all_losses_match_dense": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
