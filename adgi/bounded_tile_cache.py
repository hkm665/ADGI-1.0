"""Byte-bounded LRU cache for fixed-size optimizer-state tiles."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Callable
import torch

@dataclass
class _Entry:
    tensor: torch.Tensor
    dirty: bool

class BoundedTileCache:
    """Experimental cache. The writer must durably store a whole tile."""
    def __init__(self, *, max_bytes: int, loader: Callable[[str], torch.Tensor],
                 writer: Callable[[str, torch.Tensor], None]):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        if not callable(loader) or not callable(writer):
            raise TypeError("loader and writer must be callable")
        self.max_bytes, self.loader, self.writer = max_bytes, loader, writer
        self._entries = OrderedDict()
        self._resident_bytes = 0
        self._lock = RLock()
        self._transaction_active = False

    @staticmethod
    def _size(key, tensor):
        if not isinstance(key, str) or not key:
            raise ValueError("tile key must be non-empty")
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or not tensor.is_contiguous()
                or tensor.numel() == 0):
            raise ValueError("tiles must be non-empty contiguous dense CPU tensors")
        return tensor.numel() * tensor.element_size()

    @property
    def resident_bytes(self):
        with self._lock:
            return self._resident_bytes

    @property
    def resident_tiles(self):
        with self._lock:
            return len(self._entries)

    def _ensure_not_in_transaction(self):
        if self._transaction_active:
            raise RuntimeError('cache operations are unavailable inside commit callback')

    def _flush_entry(self, key, entry):
        if entry.dirty:
            self.writer(key, entry.tensor.clone())
            entry.dirty = False

    def _make_room(self, required):
        while self._resident_bytes + required > self.max_bytes:
            if not self._entries:
                raise MemoryError("cache budget exhausted")
            key, entry = next(iter(self._entries.items()))
            self._flush_entry(key, entry)
            self._resident_bytes -= self._size(key, entry.tensor)
            del self._entries[key]

    def _get(self, key):
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        value = self.loader(key)
        size = self._size(key, value)
        if size > self.max_bytes:
            raise MemoryError("tile exceeds cache budget")
        self._make_room(size)
        entry = _Entry(value.detach().clone(), False)
        self._entries[key] = entry
        self._resident_bytes += size
        return entry

    def read(self, key):
        with self._lock:
            self._ensure_not_in_transaction()
            return self._get(key).tensor.clone()

    def write(self, key, value):
        size = self._size(key, value)
        if size > self.max_bytes:
            raise MemoryError("tile exceeds cache budget")
        with self._lock:
            self._ensure_not_in_transaction()
            if key in self._entries:
                entry = self._entries[key]
                if entry.tensor.shape != value.shape or entry.tensor.dtype != value.dtype:
                    raise ValueError("tile shape and dtype cannot change")
                entry.tensor.copy_(value)
                entry.dirty = True
                self._entries.move_to_end(key)
                return
            self._make_room(size)
            self._entries[key] = _Entry(value.detach().clone(), True)
            self._resident_bytes += size

    def flush(self):
        """Write dirty tiles independently; this is not a multi-tile transaction."""
        with self._lock:
            self._ensure_not_in_transaction()
            for key, entry in list(self._entries.items()):
                self._flush_entry(key, entry)

    def flush_transaction(self, commit):
        """Commit all dirty tiles in one caller-defined transaction.

        commit receives detached CPU tensor clones keyed by stable tile key.
        It must return only after the complete transaction is authoritative.
        If it raises, all entries remain dirty. Cache mutation is serialized
        for the duration of the callback.
        """
        if not callable(commit):
            raise TypeError("commit must be callable")
        with self._lock:
            dirty = {
                key: entry.tensor.detach().clone()
                for key, entry in self._entries.items()
                if entry.dirty
            }
            if not dirty:
                return False
            self._transaction_active = True
            try:
                commit(dirty)
            finally:
                self._transaction_active = False
            for key in dirty:
                self._entries[key].dirty = False
            return True

    def invalidate(self, key, *, discard_dirty=False):
        with self._lock:
            self._ensure_not_in_transaction()
            entry = self._entries.get(key)
            if entry is None:
                return
            if entry.dirty and not discard_dirty:
                raise RuntimeError("cannot invalidate dirty tile")
            self._resident_bytes -= self._size(key, entry.tensor)
            del self._entries[key]
