"""In-memory CPU shard store for experimental optimizer-state offload.

This is a storage primitive only. It does not implement an optimizer or disk
persistence. Each moment tensor is partitioned into non-overlapping flat shards
held on CPU, and every read/write validates the shard checksum.
"""
from __future__ import annotations

import ctypes
import hashlib
from typing import Dict

import torch


def _tensor_checksum(tensor: torch.Tensor) -> str:
    # Hash the contiguous CPU storage through the buffer protocol. This keeps
    # raw-byte checksums stable across PyTorch serialization-format versions.
    contiguous = tensor.detach().contiguous()
    byte_count = contiguous.numel() * contiguous.element_size()
    raw = (ctypes.c_ubyte * byte_count).from_address(contiguous.data_ptr())
    return hashlib.sha256(raw).hexdigest()


class InMemoryCPUShardStore:
    """Store optimizer moments as validated CPU-resident flat tensor shards."""

    FORMAT_VERSION = 1

    def __init__(self, tile_size: int) -> None:
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("tile_size must be a positive integer")
        self.tile_size = tile_size
        self._entries: Dict[str, dict] = {}

    def initialize(self, key: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        if key in self._entries:
            raise ValueError(f"state key already exists: {key}")
        if not shape or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in shape):
            raise ValueError("shape must contain positive dimensions")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("unsupported optimizer-state dtype")
        count = 1
        for n in shape:
            count *= n
        shards = []
        for start in range(0, count, self.tile_size):
            end = min(start + self.tile_size, count)
            tensor = torch.zeros(end - start, dtype=dtype, device="cpu")
            shards.append({"start": start, "end": end, "tensor": tensor,
                           "sha256": _tensor_checksum(tensor)})
        self._entries[key] = {"shape": tuple(shape), "dtype": dtype, "numel": count,
                              "shards": shards}

    def _find_shard(self, key: str, start: int, end: int) -> dict:
        if key not in self._entries:
            raise KeyError(f"unknown state key: {key}")
        entry = self._entries[key]
        if start < 0 or end <= start or end > entry["numel"]:
            raise ValueError("requested interval is out of bounds")
        for shard in entry["shards"]:
            if shard["start"] == start and shard["end"] == end:
                if _tensor_checksum(shard["tensor"]) != shard["sha256"]:
                    raise RuntimeError("optimizer-state shard checksum mismatch")
                return shard
        raise KeyError("requested interval does not match a stored shard boundary")

    def read_tile(self, key: str, start: int, end: int, *, device=None) -> torch.Tensor:
        shard = self._find_shard(key, start, end)
        result = shard["tensor"].clone()
        return result.to(device=device) if device is not None else result

    def write_tile(self, key: str, start: int, end: int, value: torch.Tensor) -> None:
        shard = self._find_shard(key, start, end)
        if not isinstance(value, torch.Tensor) or value.ndim != 1:
            raise TypeError("value must be a one-dimensional tensor")
        if value.numel() != end - start:
            raise ValueError("value length does not match shard interval")
        if value.dtype != self._entries[key]["dtype"]:
            raise TypeError("value dtype does not match stored state dtype")
        shard["tensor"] = value.detach().to(device="cpu").contiguous().clone()
        shard["sha256"] = _tensor_checksum(shard["tensor"])

    def iter_tiles(self):
        """Yield validated, bounded-size tile copies in stable key/offset order."""
        for key in sorted(self._entries):
            entry = self._entries[key]
            for shard in entry["shards"]:
                checked = self._find_shard(key, shard["start"], shard["end"])
                yield {
                    "key": key,
                    "shape": tuple(entry["shape"]),
                    "dtype": entry["dtype"],
                    "numel": entry["numel"],
                    "start": checked["start"],
                    "end": checked["end"],
                    "tensor": checked["tensor"].clone(),
                    "sha256": checked["sha256"],
                }

    @classmethod
    def from_tiles(cls, tile_size: int, records):
        """Build an isolated candidate store directly from a validated tile stream.

        Unlike initialize-then-replace, this allocates each restored tile only
        once. The caller may install the candidate only after full exhaustion;
        malformed or missing input leaves any live store untouched.
        """
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("tile_size must be a positive integer")
        candidate = cls(tile_size)
        current_key = None
        current_entry = None
        cursor = 0
        completed = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("tile record must be a mapping")
            key = record.get("key")
            shape, dtype, numel = record.get("shape"), record.get("dtype"), record.get("numel")
            start, end = record.get("start"), record.get("end")
            tensor, checksum = record.get("tensor"), record.get("sha256")
            if not isinstance(key, str) or not key:
                raise ValueError("tile key must be a non-empty string")
            if current_key != key:
                if current_key is not None:
                    if cursor != current_entry["numel"]:
                        raise ValueError("tile stream ended before tensor coverage was complete")
                    completed.add(current_key)
                if key in completed or (current_key is not None and key < current_key):
                    raise ValueError("tile keys must be unique and sorted")
                if (not isinstance(shape, (tuple, list)) or not shape
                        or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)):
                    raise ValueError("invalid tile tensor shape")
                expected_numel = 1
                for dim in shape:
                    expected_numel *= dim
                if isinstance(numel, bool) or not isinstance(numel, int) or numel != expected_numel:
                    raise ValueError("tile tensor element count mismatch")
                if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                    raise TypeError("unsupported tile tensor dtype")
                current_key = key
                current_entry = {"shape": tuple(shape), "dtype": dtype, "numel": numel, "shards": []}
                candidate._entries[key] = current_entry
                cursor = 0
            if (tuple(shape) != current_entry["shape"] or dtype != current_entry["dtype"]
                    or numel != current_entry["numel"]):
                raise ValueError("inconsistent tile tensor metadata")
            if (isinstance(start, bool) or not isinstance(start, int) or start != cursor
                    or isinstance(end, bool) or not isinstance(end, int)
                    or end <= start or end > numel):
                raise ValueError("tile intervals must be contiguous and ordered")
            expected_end = min(start + tile_size, numel)
            if end != expected_end:
                raise ValueError("tile interval does not match configured tile size")
            if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                    or tensor.layout != torch.strided or tensor.dtype != dtype
                    or tensor.ndim != 1 or tensor.numel() != end - start
                    or not tensor.is_contiguous()):
                raise ValueError("tile payload metadata mismatch")
            if not isinstance(checksum, str) or checksum != _tensor_checksum(tensor):
                raise RuntimeError("tile payload checksum mismatch")
            restored = tensor.detach().clone()
            current_entry["shards"].append({
                "start": start, "end": end, "tensor": restored, "sha256": checksum,
            })
            cursor = end
        if current_key is not None and cursor != current_entry["numel"]:
            raise ValueError("tile stream ended before tensor coverage was complete")
        return candidate

    def state_dict(self) -> dict:
        entries = {}
        for key, entry in self._entries.items():
            entries[key] = {
                "shape": entry["shape"],
                "dtype": str(entry["dtype"]),
                "numel": entry["numel"],
                "shards": [
                    {"start": s["start"], "end": s["end"],
                     "tensor": s["tensor"].clone(), "sha256": s["sha256"]}
                    for s in entry["shards"]
                ],
            }
        return {"format_version": self.FORMAT_VERSION, "tile_size": self.tile_size,
                "entries": entries}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("unsupported optimizer-state shard format")
        tile_size = state.get("tile_size")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("invalid shard tile size")
        incoming = state.get("entries")
        if not isinstance(incoming, dict):
            raise ValueError("invalid shard entries")
        rebuilt = InMemoryCPUShardStore(tile_size)
        allowed_dtypes = {
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "torch.float32": torch.float32,
            "torch.float64": torch.float64,
        }
        for key, entry in incoming.items():
            if not isinstance(key, str) or not key:
                raise ValueError("optimizer-state shard key must be a non-empty string")
            if not isinstance(entry, dict):
                raise ValueError("optimizer-state shard entry must be a mapping")
            dtype_name = entry.get("dtype")
            if not isinstance(dtype_name, str) or dtype_name not in allowed_dtypes:
                raise ValueError("invalid optimizer-state shard dtype metadata")
            dtype = allowed_dtypes[dtype_name]
            shape = entry.get("shape")
            if (not isinstance(shape, (tuple, list)) or not shape
                    or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
                           for dim in shape)):
                raise ValueError("invalid optimizer-state shard shape metadata")
            normalized_shape = tuple(shape)
            expected_numel = 1
            for dim in normalized_shape:
                expected_numel *= dim
            if (isinstance(entry.get("numel"), bool)
                    or not isinstance(entry.get("numel"), int)
                    or entry["numel"] != expected_numel):
                raise ValueError("optimizer-state shard element-count metadata mismatch")
            rebuilt.initialize(key, normalized_shape, dtype)
            expected = rebuilt._entries[key]["shards"]
            supplied = entry.get("shards")
            if not isinstance(supplied, list) or len(supplied) != len(expected):
                raise ValueError("missing or extra optimizer-state shards")
            for wanted, given in zip(expected, supplied):
                if not isinstance(given, dict):
                    raise ValueError("optimizer-state shard record must be a mapping")
                if (given.get("start"), given.get("end")) != (wanted["start"], wanted["end"]):
                    raise ValueError("optimizer-state shard intervals are not contiguous")
                tensor = given.get("tensor")
                if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                    raise TypeError("serialized optimizer-state shards must be CPU tensors")
                if tensor.dtype != dtype or tensor.ndim != 1 or tensor.numel() != wanted["end"] - wanted["start"]:
                    raise ValueError("optimizer-state shard tensor metadata mismatch")
                checksum = given.get("sha256")
                if not isinstance(checksum, str) or checksum != _tensor_checksum(tensor):
                    raise RuntimeError("optimizer-state shard checksum mismatch")
                wanted["tensor"] = tensor.detach().clone().contiguous()
                wanted["sha256"] = checksum
        self.tile_size = rebuilt.tile_size
        self._entries = rebuilt._entries
