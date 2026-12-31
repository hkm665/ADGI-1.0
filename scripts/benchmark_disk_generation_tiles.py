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

        # Verify both ends of each restored tensor without assembling a full tensor.
        last_start = ((numel - 1) // tile_numel) * tile_numel
        for key in ("moment_m", "moment_v"):
            expected = 0.125 if key == "moment_m" else 0.25
            for offset in sorted({0, last_start}):
                end = min(offset + tile_numel, numel)
                actual = restored.read_tile(key, offset, end)
                if not torch.equal(actual, torch.full_like(actual, expected)):
                    raise AssertionError(f"restored values differ for {key} at {offset}")

        return {
            "numel_per_moment": numel,
            "tile_numel": tile_numel,
            "moment_tensor_count": 2,
            "tiles_per_moment": (numel + tile_numel - 1) // tile_numel,
            "total_shard_files": 2 * ((numel + tile_numel - 1) // tile_numel),
            "tile_payload_bytes": tile_numel * torch.tensor([], dtype=torch.float32).element_size(),
            "minimum_file_syncs": 2 * ((numel + tile_numel - 1) // tile_numel) + 2,
            "source_state_bytes": 2 * numel * torch.tensor([], dtype=torch.float32).element_size(),
            "generation": generation,
            "disk_bytes": bytes_on_disk,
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
