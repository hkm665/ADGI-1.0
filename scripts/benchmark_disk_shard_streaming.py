"""Measure host RSS and I/O for bounded-tile optimizer-state disk round trips.

This is a CPU-only accounting benchmark. It deliberately reports the full
source and restore-candidate moment stores separately from the transient tile
payload size; it does not claim that restoring moments reduces total host RAM.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import torch

from adgi.disk_generation_store import DiskTensorGenerationStore
from adgi.optimizer_state_shards import InMemoryCPUShardStore


def current_rss_kib() -> int | None:
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text("utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


def peak_rss_kib() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes. The workflow runs on Linux.
    return int(value if os.name == "posix" and Path("/proc/self/status").exists()
               else value / 1024)


def run(numel: int, tile_size: int) -> dict:
    source = InMemoryCPUShardStore(tile_size)
    source.initialize("parameter_0.exp_avg", (numel,), torch.float32)
    source.initialize("parameter_0.exp_avg_sq", (numel,), torch.float32)
    source_bytes = 2 * numel * torch.tensor([], dtype=torch.float32).element_size()
    rss_after_source = current_rss_kib()

    with tempfile.TemporaryDirectory() as directory:
        disk = DiskTensorGenerationStore(directory, tile_numel=tile_size)
        publish_started = time.perf_counter()
        generation = disk.publish_tiles(
            source.iter_tiles(),
            tensor_metadata={
                key: {"shape": list(entry["shape"]), "dtype": entry["dtype"],
                      "numel": entry["numel"]}
                for key, entry in source._entries.items()
            },
            step=1,
            expected_parent=None,
        )
        publish_seconds = time.perf_counter() - publish_started
        rss_after_publish = current_rss_kib()

        restore_started = time.perf_counter()
        restored = InMemoryCPUShardStore.from_tiles(tile_size, disk.iter_current_tiles())
        restore_seconds = time.perf_counter() - restore_started
        rss_after_restore = current_rss_kib()

        source_iter = source.iter_tiles()
        restored_iter = restored.iter_tiles()
        compared_tiles = 0
        for expected, actual in zip(source_iter, restored_iter, strict=True):
            if (expected["key"] != actual["key"] or expected["start"] != actual["start"]
                    or expected["end"] != actual["end"]
                    or not torch.equal(expected["tensor"], actual["tensor"])):
                raise AssertionError("disk round-trip tile mismatch")
            compared_tiles += 1

        generation_dir = disk.generations / f"gen-{generation:020d}"
        disk_bytes = sum(path.stat().st_size for path in generation_dir.iterdir()
                         if path.is_file())
        manifest = json.loads((generation_dir / "manifest.json").read_text("utf-8"))
        shard_count = sum(len(record["shards"]) for record in manifest["tensors"].values())

    return {
        "benchmark": "cpu_optimizer_state_disk_tile_round_trip",
        "numel_per_moment": numel,
        "moment_tensor_count": 2,
        "tile_numel": tile_size,
        "source_moment_bytes": source_bytes,
        "restore_candidate_moment_bytes": source_bytes,
        "max_tile_payload_bytes": tile_size * 4,
        "disk_generation_bytes": disk_bytes,
        "disk_shard_count": shard_count,
        "tiles_compared": compared_tiles,
        "publish_seconds": round(publish_seconds, 6),
        "restore_seconds": round(restore_seconds, 6),
        "rss_after_source_kib": rss_after_source,
        "rss_after_publish_kib": rss_after_publish,
        "rss_after_restore_kib": rss_after_restore,
        "process_peak_rss_kib": peak_rss_kib(),
        "interpretation": (
            "Tile payloads are bounded, but source moments and the complete "
            "restore candidate both reside in host RAM. This benchmark does "
            "not demonstrate total host-memory reduction."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--numel", type=int, default=1_048_576)
    parser.add_argument("--tile-size", type=int, default=65_536)
    args = parser.parse_args()
    if args.numel <= 0 or args.tile_size <= 0:
        parser.error("--numel and --tile-size must be positive")
    print(json.dumps(run(args.numel, args.tile_size), sort_keys=True))


if __name__ == "__main__":
    main()
