"""Transactional bridge from dirty bounded-cache tiles to disk generations.

This adapter republishes a complete generation: clean tiles stream from the
current immutable generation and dirty resident tiles overlay matching slots.
It is experimental and requires an already-published base generation.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch

from adgi.disk_generation_store import (
    DiskTensorGenerationStore,
    _tensor_checksum_for_disk,
)


def cache_tile_key(tensor_key: str, start: int) -> str:
    """Return the stable cache key for one tensor tile."""
    if not isinstance(tensor_key, str) or not tensor_key:
        raise ValueError("tensor_key must be non-empty")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("tile start must be a non-negative integer")
    return f"{tensor_key}.tile-{start:020d}"


def publish_cached_tiles(
    cache,
    store: DiskTensorGenerationStore,
    *,
    step: int,
    expected_parent: int,
    generation_metadata: Mapping | None = None,
    stage_hook=None,
) -> int:
    """Atomically publish dirty cache tiles as one complete new generation.

    The current generation is the immutable baseline. Dirty cache keys use
    cache_tile_key(tensor_key, tile_start). The adapter streams every baseline
    tile and overlays dirty snapshots, then DiskTensorGenerationStore publishes
    exactly one CURRENT pointer. Cache dirty flags clear only after publication
    succeeds. The caller must ensure no optimizer update races this operation.
    """
    if not isinstance(store, DiskTensorGenerationStore):
        raise TypeError("store must be a DiskTensorGenerationStore")
    generation_meta, manifest = store.current_generation_metadata()
    parent = manifest["generation"]
    if isinstance(expected_parent, bool) or not isinstance(expected_parent, int) or expected_parent < 0:
        raise ValueError("expected_parent must be a non-negative generation number")
    if expected_parent != parent:
        raise RuntimeError(f"stale cache generation: expected {expected_parent}, current {parent}")
    tensor_metadata = {
        key: {
            "shape": tuple(record["shape"]),
            "dtype": record["dtype"],
            "numel": record["numel"],
        }
        for key, record in manifest["tensors"].items()
    }
    published_generation = None

    def commit(dirty: Mapping[str, torch.Tensor]) -> None:
        nonlocal published_generation
        consumed = set()

        def merged_tiles():
            for record in store.iter_current_tiles():
                key = cache_tile_key(record["key"], record["start"])
                tensor = dirty.get(key, record["tensor"])
                if key in dirty:
                    consumed.add(key)
                yield {
                    "key": record["key"],
                    "shape": record["shape"],
                    "dtype": record["dtype"],
                    "numel": record["numel"],
                    "start": record["start"],
                    "end": record["end"],
                    "tensor": tensor,
                    "sha256": _tensor_checksum_for_disk(tensor),
                }
            if consumed != set(dirty):
                missing = sorted(set(dirty) - consumed)
                raise ValueError(f"dirty cache tiles do not match current generation: {missing}")

        published_generation = store.publish_tiles(
            merged_tiles(),
            tensor_metadata=tensor_metadata,
            step=step,
            expected_parent=parent,
            generation_metadata=dict(generation_meta if generation_metadata is None
                                     else generation_metadata),
            stage_hook=stage_hook,
        )

    cache.flush_transaction(commit)
    if published_generation is None:
        return parent
    return published_generation
