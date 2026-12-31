"""Measure CPU RSS and disk I/O for the experimental tile checkpoint path.

This is a diagnostic benchmark, not a performance assertion. Run on Linux so
/proc/self/status can report current RSS and high-water RSS.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adgi.disk_generation_store import DiskTensorGenerationStore
from adgi.optimizer_state_shards import InMemoryCPUShardStore


def _rss_kib() -> dict[str, int | None]:
    result: dict[str, int | None] = {"rss_kib": None, "hwm_kib": None}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                result["rss_kib"] = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                result["hwm_kib"] = int(line.split()[1])
    except OSError:
        pass
    return result


def _disk_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _unique_inode_bytes(root: Path) -> int:
    seen = set()
    total = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in seen:
            seen.add(identity)
            total += stat.st_size
    return total


def _progress(label: str):
    count = 0

    def report(stage: str) -> None:
        nonlocal count
        if stage == "after_shard":
            count += 1
            print(f"{label}: completed shard {count}", flush=True)

    return report


def _report_restore_progress(tiles):
    for count, tile in enumerate(tiles, start=1):
        print(f"restore: decoded shard {count}", flush=True)
        yield tile


def run(numel: int, tile_numel: int) -> dict:
    if numel <= 0 or tile_numel <= 0:
        raise ValueError("numel and tile_numel must be positive")
    if numel < tile_numel:
        tile_numel = numel

    source = InMemoryCPUShardStore(tile_size=tile_numel)
    for key in ("moment_m", "moment_v"):
        source.initialize(key, (numel,), torch.float32)
        for start in range(0, numel, tile_numel):
            end = min(start + tile_numel, numel)
            values = torch.full((end - start,), 0.125 if key == "moment_m" else 0.25)
            source.write_tile(key, start, end, values)

    baseline = _rss_kib()
    with tempfile.TemporaryDirectory(prefix="adgi-tile-bench-") as directory:
        root = Path(directory)
        disk = DiskTensorGenerationStore(root, tile_numel=tile_numel)
        start = time.perf_counter()
        generation = disk.publish_tiles(
            source.iter_tiles(),
            step=1,
            expected_parent=None,
            generation_metadata={"benchmark": "synthetic_cpu_moments"},
            stage_hook=_progress("publish"),
        )
        publish_seconds = time.perf_counter() - start
        after_publish = _rss_kib()
        bytes_on_disk = _disk_bytes(root)

        start = time.perf_counter()
        restored = InMemoryCPUShardStore.from_tiles(tile_numel, _report_restore_progress(disk.iter_current_tiles()))
        restore_seconds = time.perf_counter() - start
        after_restore = _rss_kib()

        # Verify every restored tile without assembling full tensors.
        validated_tiles = 0
        for tile in restored.iter_tiles():
            expected = 0.125 if tile["key"] == "moment_m" else 0.25
            if not torch.equal(tile["tensor"], torch.full_like(tile["tensor"], expected)):
                raise AssertionError(
                    f"restored values differ for {tile['key']} at {tile['start']}"
                )
            validated_tiles += 1

        # Change exactly one logical tile, then measure the incremental generation.
        changed_end = min(tile_numel, numel)
        source.write_tile(
            "moment_m", 0, changed_end,
            torch.full((changed_end,), 0.5, dtype=torch.float32),
        )
        start = time.perf_counter()
        incremental_generation = disk.publish_tiles(
            source.iter_tiles(),
            step=2,
            expected_parent=generation,
            generation_metadata={"benchmark": "synthetic_cpu_moments", "incremental": True},
            stage_hook=_progress("incremental_publish"),
        )
        incremental_publish_seconds = time.perf_counter() - start
        incremental_manifest = disk.current_generation_metadata()[1]
        storage_summary = incremental_manifest.get("storage_summary", {})
        incremental_disk_bytes = _disk_bytes(root)
        incremental_unique_inode_bytes = _unique_inode_bytes(root)

        # Restore the committed incremental generation and verify every tile.
        incremental_restored = InMemoryCPUShardStore.from_tiles(
            tile_numel, _report_restore_progress(disk.iter_current_tiles())
        )
        incremental_validated_tiles = 0
        for tile in incremental_restored.iter_tiles():
            if tile["key"] == "moment_m" and tile["start"] == 0:
                expected = 0.5
            elif tile["key"] == "moment_m":
                expected = 0.125
            else:
                expected = 0.25
            if not torch.equal(tile["tensor"], torch.full_like(tile["tensor"], expected)):
                raise AssertionError(
                    f"incremental restore differs for {tile['key']} at {tile['start']}"
                )
            incremental_validated_tiles += 1

        # Measure a 50%-changed follow-up generation (or all tiles for tiny cases).
        changed_tiles_per_tensor = max(1, ((numel + tile_numel - 1) // tile_numel) // 2)
        for key, value in (("moment_m", 0.75), ("moment_v", 0.5)):
            for tile_index in range(changed_tiles_per_tensor):
                start_offset = tile_index * tile_numel
                end_offset = min(start_offset + tile_numel, numel)
                source.write_tile(
                    key, start_offset, end_offset,
                    torch.full((end_offset - start_offset,), value, dtype=torch.float32),
                )
        start = time.perf_counter()
        half_update_generation = disk.publish_tiles(
            source.iter_tiles(),
            step=3,
            expected_parent=incremental_generation,
            generation_metadata={"benchmark": "synthetic_cpu_moments", "changed_fraction": "approximately_half"},
            stage_hook=_progress("half_update_publish"),
        )
        half_update_publish_seconds = time.perf_counter() - start
        half_update_manifest = disk.current_generation_metadata()[1]
        half_update_storage_summary = half_update_manifest.get("storage_summary", {})
        half_update_disk_bytes_logical = _disk_bytes(root)
        half_update_disk_bytes_unique_inode = _unique_inode_bytes(root)
        half_update_restored = InMemoryCPUShardStore.from_tiles(
            tile_numel, _report_restore_progress(disk.iter_current_tiles())
        )
        half_update_validated_tiles = 0
        for tile in half_update_restored.iter_tiles():
            boundary = changed_tiles_per_tensor * tile_numel
            if tile["key"] == "moment_m":
                expected = 0.75 if tile["start"] < boundary else 0.125
            else:
                expected = 0.5 if tile["start"] < boundary else 0.25
            if not torch.equal(tile["tensor"], torch.full_like(tile["tensor"], expected)):
                raise AssertionError(
                    f"half-update restore differs for {tile['key']} at {tile['start']}"
                )
            half_update_validated_tiles += 1

        return {
            "numel_per_moment": numel,
            "tile_numel": tile_numel,
            "moment_tensor_count": 2,
            "tiles_per_moment": (numel + tile_numel - 1) // tile_numel,
            "total_shard_files": 2 * ((numel + tile_numel - 1) // tile_numel),
            "validated_restore_tiles": validated_tiles,
            "tile_payload_bytes": tile_numel * torch.tensor([], dtype=torch.float32).element_size(),
            "minimum_file_syncs": 2 * ((numel + tile_numel - 1) // tile_numel) + 2,
            "source_state_bytes": 2 * numel * torch.tensor([], dtype=torch.float32).element_size(),
            "generation": generation,
            "disk_bytes": bytes_on_disk,
            "incremental_generation": incremental_generation,
            "incremental_publish_seconds": round(incremental_publish_seconds, 6),
            "incremental_storage_summary": storage_summary,
            "incremental_disk_bytes_logical": incremental_disk_bytes,
            "incremental_disk_bytes_unique_inode": incremental_unique_inode_bytes,
            "incremental_validated_restore_tiles": incremental_validated_tiles,
            "half_update_generation": half_update_generation,
            "half_update_changed_tiles_per_tensor": changed_tiles_per_tensor,
            "half_update_publish_seconds": round(half_update_publish_seconds, 6),
            "half_update_storage_summary": half_update_storage_summary,
            "half_update_disk_bytes_logical": half_update_disk_bytes_logical,
            "half_update_disk_bytes_unique_inode": half_update_disk_bytes_unique_inode,
            "half_update_validated_restore_tiles": half_update_validated_tiles,
            "publish_seconds": round(publish_seconds, 6),
            "restore_seconds": round(restore_seconds, 6),
            "rss_before_publish": baseline,
            "rss_after_publish": after_publish,
            "rss_after_restore": after_restore,
            "interpretation": (
                "RSS includes source and restored candidate stores; this measures "
                "the current CPU prototype, not bounded total host memory or CUDA offload."
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--numel", type=int, default=262144)
    parser.add_argument("--tile-numel", type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(run(args.numel, args.tile_numel), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
