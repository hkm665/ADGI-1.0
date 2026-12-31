"""Transactional bridge from dirty bounded-cache tiles to disk generations.

This adapter republishes a complete generation: clean tiles stream from the
current immutable generation and dirty resident tiles overlay matching slots.
It is experimental and requires an already-published base generation.
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping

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


def _publish_cached_tiles_impl(
    cache,
    store: DiskTensorGenerationStore,
    *,
    step: int,
    expected_parent: int,
    generation_metadata: Mapping | None = None,
    staged_tiles: MutableMapping[str, torch.Tensor] | None = None,
    stage_hook=None,
) -> int:
    """Atomically publish dirty cache tiles as one complete new generation.

    The current generation is the immutable baseline. Dirty cache keys use
    cache_tile_key(tensor_key, tile_start). The adapter streams every baseline
    tile and overlays dirty snapshots, then DiskTensorGenerationStore publishes
    exactly one CURRENT pointer. Cache dirty flags clear only after publication
    succeeds. Evicted dirty tiles can be supplied through staged_tiles, a
    mutable mapping populated by the cache writer; it is cleared only after
    publication. The caller must prevent optimizer updates during publication.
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
    if staged_tiles is not None and not isinstance(staged_tiles, MutableMapping):
        raise TypeError("staged_tiles must be a mutable mapping or DiskTileStagingArea")
    if staged_tiles is not None and hasattr(staged_tiles, "base_generation"):
        if staged_tiles.base_generation != parent:
            if manifest.get("parent_generation") != staged_tiles.base_generation:
                raise RuntimeError("disk staging area is not owned by the immediately preceding generation")
            staged_keys = set(staged_tiles.keys())
            matched = set()
            for record in store.iter_current_tiles():
                key = cache_tile_key(record["key"], record["start"])
                if key in staged_keys:
                    if not torch.equal(staged_tiles[key], record["tensor"]):
                        raise RuntimeError("disk staging area belongs to a stale base generation")
                    matched.add(key)
            if matched != staged_keys:
                raise RuntimeError("disk staging area belongs to a stale base generation")
            # A prior publish may have replaced CURRENT and then raised. If
            # every staged value is already present, reconcile without replay.
            staged_tiles.clear()
            staged_tiles.rebase(parent)
        staged_tiles.validate_all()
    published_generation = None

    def commit(dirty: Mapping[str, torch.Tensor]) -> None:
        nonlocal published_generation
        # Load staged payloads one at a time; do not materialize the disk
        # staging area as an in-memory dictionary.
        resident = {key: value.detach().clone() for key, value in dirty.items()}
        staged_keys = set(staged_tiles.keys()) if staged_tiles is not None else set()
        consumed = set()

        def merged_tiles():
            # publish_tiles holds the store's exclusive publication lock
            # while consuming this stream. Use its lock-protected internal
            # reader to avoid recursively acquiring a shared flock here.
            for record in store._iter_current_tiles_unlocked():
                key = cache_tile_key(record["key"], record["start"])
                if key in resident:
                    tensor = resident[key]
                    consumed.add(key)
                elif key in staged_keys:
                    tensor = staged_tiles[key]
                    consumed.add(key)
                else:
                    tensor = record["tensor"]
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
            expected_keys = staged_keys | set(resident)
            if consumed != expected_keys:
                missing = sorted(expected_keys - consumed)
                raise ValueError(f"staged or dirty cache tiles do not match current generation: {missing}")

        published_generation = store.publish_tiles(
            merged_tiles(),
            tensor_metadata=tensor_metadata,
            step=step,
            expected_parent=parent,
            generation_metadata=dict(generation_meta if generation_metadata is None
                                     else generation_metadata),
            stage_hook=stage_hook,
        )

    if cache.flush_transaction(commit):
        pass
    elif staged_tiles:
        commit({})
    if published_generation is None:
        return parent
    if staged_tiles is not None:
        staged_tiles.clear()
        if hasattr(staged_tiles, "rebase"):
            staged_tiles.rebase(published_generation)
    return published_generation


def publish_cached_tiles(
    cache,
    store: DiskTensorGenerationStore,
    *,
    step: int,
    expected_parent: int,
    generation_metadata: Mapping | None = None,
    staged_tiles: MutableMapping[str, torch.Tensor] | None = None,
    stage_hook=None,
    step_lock=None,
) -> int:
    """Publish while holding the same exclusive lock used by optimizer steps.

    When supplied, step_lock must be a context-manager lock that every
    optimizer-state/model-parameter update also acquires. This makes the
    checkpoint snapshot mutually exclusive with those updates. Omitting the
    lock preserves the legacy caller-managed synchronization contract.
    """
    args = {
        "step": step,
        "expected_parent": expected_parent,
        "generation_metadata": generation_metadata,
        "staged_tiles": staged_tiles,
        "stage_hook": stage_hook,
    }
    if step_lock is not None and (
            not callable(getattr(step_lock, "__enter__", None))
            or not callable(getattr(step_lock, "__exit__", None))):
        raise TypeError("step_lock must be a context-manager lock")

    # Hold the staging-directory lease for the entire snapshot, generation
    # publication, clear, and rebase sequence. Individual mapping methods are
    # reentrant under this transaction, while other threads/processes block.
    if staged_tiles is not None and callable(getattr(staged_tiles, "transaction", None)):
        with staged_tiles.transaction():
            if step_lock is None:
                return _publish_cached_tiles_impl(cache, store, **args)
            with step_lock:
                return _publish_cached_tiles_impl(cache, store, **args)
    if step_lock is None:
        return _publish_cached_tiles_impl(cache, store, **args)
    with step_lock:
        return _publish_cached_tiles_impl(cache, store, **args)
