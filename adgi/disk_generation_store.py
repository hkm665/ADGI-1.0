"""Crash-conscious immutable generation store for CPU optimizer tensor state.

This is an experimental POSIX-local-filesystem primitive, not wired into training.
Each generation contains immutable tensor shard files and a manifest; CURRENT is
the only publication/commit pointer. See the research design for durability limits.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Mapping

import torch


_FORMAT_VERSION = 1
_GENERATION_RE = re.compile(r"^gen-(\d{20})$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()




def _tensor_checksum_for_disk(tensor: torch.Tensor) -> str:
    raw = bytes(tensor.detach().contiguous().view(torch.uint8).untyped_storage())
    return hashlib.sha256(raw).hexdigest()

class DiskTensorGenerationStore:
    """Publish/load named CPU tensors as immutable, checksummed generations."""

    def __init__(self, root: str | os.PathLike[str], tile_numel: int = 1_000_000):
        if isinstance(tile_numel, bool) or not isinstance(tile_numel, int) or tile_numel <= 0:
            raise ValueError("tile_numel must be a positive integer")
        self.root = Path(root)
        self.generations = self.root / "generations"
        self.tile_numel = tile_numel
        self.generations.mkdir(parents=True, exist_ok=True)

    def _read_current(self) -> tuple[int, str] | None:
        pointer = self.root / "CURRENT"
        if not pointer.exists():
            return None
        try:
            value = json.loads(pointer.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("CURRENT pointer is unreadable") from exc
        if (not isinstance(value, dict) or isinstance(value.get("generation"), bool)
                or not isinstance(value.get("generation"), int) or value["generation"] < 0
                or not isinstance(value.get("manifest_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", value["manifest_sha256"])):
            raise RuntimeError("CURRENT pointer metadata is invalid")
        return value["generation"], value["manifest_sha256"]

    def publish(self, tensors: Mapping[str, torch.Tensor], *, step: int,
                expected_parent: int | None = None,
                stage_hook: Callable[[str], None] | None = None) -> int:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if expected_parent is not None and (
                isinstance(expected_parent, bool) or not isinstance(expected_parent, int)
                or expected_parent < 0):
            raise ValueError("expected_parent must be a non-negative integer or None")
        if stage_hook is not None and not callable(stage_hook):
            raise TypeError("stage_hook must be callable")
        if not isinstance(tensors, Mapping) or not tensors:
            raise ValueError("tensors must be a non-empty mapping")
        normalized = {}
        for key, tensor in tensors.items():
            if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key):
                raise ValueError("tensor keys must use safe stable identifiers")
            if key in normalized or not isinstance(tensor, torch.Tensor):
                raise TypeError("each key must map to one tensor")
            if tensor.device.type != "cpu" or tensor.layout != torch.strided:
                raise ValueError("only dense CPU tensors are supported")
            if not tensor.is_contiguous():
                raise ValueError("tensors must be contiguous to avoid an implicit full-size copy")
            if tensor.numel() == 0:
                raise ValueError("zero-element tensors are not supported")
            if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                raise TypeError("unsupported tensor dtype")
            # Keep a detached view; do not clone the complete tensor before
            # tiled serialization. Callers must keep source tensors unchanged
            # until publish returns.
            normalized[key] = tensor.detach()

        lock_path = self.root / ".publish.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            current = self._read_current()
            parent = current[0] if current else None
            if expected_parent != parent:
                raise RuntimeError(f"generation conflict: expected parent {expected_parent}, current {parent}")
            existing_ids = []
            for child in self.generations.iterdir():
                match = _GENERATION_RE.fullmatch(child.name)
                if match and child.is_dir():
                    existing_ids.append(int(match.group(1)))
            # An orphan may remain if the process died after generation rename
            # but before CURRENT publication. Never reuse its immutable name.
            generation = max(existing_ids, default=-1) + 1
            final_name = f"gen-{generation:020d}"
            final_dir = self.generations / final_name

            temp_dir = Path(tempfile.mkdtemp(prefix=f".{final_name}.", suffix=".tmp", dir=self.generations))
            try:
                records = {}
                for key in sorted(normalized):
                    tensor = normalized[key]
                    flat = tensor.reshape(-1)
                    shard_records = []
                    for index, start in enumerate(range(0, flat.numel(), self.tile_numel)):
                        end = min(start + self.tile_numel, flat.numel())
                        filename = f"{key}.{index:08d}.pt"
                        target = temp_dir / filename
                        with target.open("wb") as stream:
                            torch.save(flat[start:end].clone(), stream)
                            stream.flush()
                            os.fsync(stream.fileno())
                        shard_records.append({
                            "file": filename, "start": start, "end": end,
                            "bytes": target.stat().st_size, "sha256": _sha256(target),
                        })
                        if stage_hook is not None:
                            stage_hook("after_shard")
                    records[key] = {
                        "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "numel": tensor.numel(), "shards": shard_records,
                    }
                manifest = {
                    "format_version": _FORMAT_VERSION, "generation": generation,
                    "parent_generation": parent, "step": step,
                    "tile_numel": self.tile_numel, "tensors": records,
                }
                manifest_path = temp_dir / "manifest.json"
                manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), "utf-8")
                with manifest_path.open("rb") as stream:
                    os.fsync(stream.fileno())
                if stage_hook is not None:
                    stage_hook("after_manifest")
                _fsync_dir(temp_dir)
                os.replace(temp_dir, final_dir)
                _fsync_dir(self.generations)
                if stage_hook is not None:
                    stage_hook("after_generation_rename")

                manifest_digest = _sha256(final_dir / "manifest.json")
                pointer_tmp = self.root / f".CURRENT.{os.getpid()}.tmp"
                with pointer_tmp.open("w", encoding="utf-8") as stream:
                    json.dump({"generation": generation, "manifest_sha256": manifest_digest},
                              stream, sort_keys=True, separators=(",", ":"))
                    stream.flush()
                    os.fsync(stream.fileno())
                if stage_hook is not None:
                    stage_hook("after_current_temp")
                os.replace(pointer_tmp, self.root / "CURRENT")
                if stage_hook is not None:
                    stage_hook("after_current_replace")
                _fsync_dir(self.root)
                return generation
            except BaseException:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                pointer_tmp = self.root / f".CURRENT.{os.getpid()}.tmp"
                if pointer_tmp.exists():
                    pointer_tmp.unlink()
                raise
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


    def publish_tiles(self, records, *, step: int, expected_parent: int | None = None,
                      stage_hook: Callable[[str], None] | None = None,
                      generation_metadata: Mapping | None = None) -> int:
        """Publish a sorted tile stream without assembling complete tensors.

        Records use the InMemoryCPUShardStore.iter_tiles() schema. The stream
        must be ordered by key and contiguous offset; only one tile is staged
        at a time. The caller must keep its source stable until this returns.
        """
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if expected_parent is not None and (
                isinstance(expected_parent, bool) or not isinstance(expected_parent, int)
                or expected_parent < 0):
            raise ValueError("expected_parent must be a non-negative integer or None")
        if stage_hook is not None and not callable(stage_hook):
            raise TypeError("stage_hook must be callable")

        lock_path = self.root / ".publish.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            current = self._read_current()
            parent = current[0] if current else None
            if expected_parent != parent:
                raise RuntimeError(f"generation conflict: expected parent {expected_parent}, current {parent}")
            existing_ids = []
            for child in self.generations.iterdir():
                match = _GENERATION_RE.fullmatch(child.name)
                if match and child.is_dir():
                    existing_ids.append(int(match.group(1)))
            generation = max(existing_ids, default=-1) + 1
            final_dir = self.generations / f"gen-{generation:020d}"
            temp_dir = Path(tempfile.mkdtemp(prefix=f".gen-{generation:020d}.",
                                             suffix=".tmp", dir=self.generations))
            pointer_tmp = self.root / f".CURRENT.{os.getpid()}.tmp"
            try:
                records_by_key = {}
                current_key = None
                current_meta = None
                cursor = 0
                shard_records = []
                seen_keys = set()
                for record in records:
                    if not isinstance(record, dict):
                        raise ValueError("tile record must be a mapping")
                    key = record.get("key")
                    shape, dtype = record.get("shape"), record.get("dtype")
                    numel, start, end = record.get("numel"), record.get("start"), record.get("end")
                    tensor, checksum = record.get("tensor"), record.get("sha256")
                    if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key):
                        raise ValueError("tile key must use a safe stable identifier")
                    if current_key != key:
                        if current_key is not None:
                            if cursor != current_meta["numel"]:
                                raise ValueError("tile stream ended before tensor coverage was complete")
                            records_by_key[current_key] = {
                                **current_meta, "shards": shard_records}
                        if key in seen_keys or (current_key is not None and key <= current_key):
                            raise ValueError("tile keys must be unique and sorted")
                        if (not isinstance(shape, (tuple, list)) or not shape
                                or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
                                       for dim in shape)):
                            raise ValueError("invalid tile tensor shape")
                        expected_numel = 1
                        for dim in shape:
                            expected_numel *= dim
                        if isinstance(numel, bool) or not isinstance(numel, int) or numel != expected_numel:
                            raise ValueError("tile tensor element count mismatch")
                        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                            raise TypeError("unsupported tile tensor dtype")
                        current_key = key
                        seen_keys.add(key)
                        current_meta = {"shape": list(shape), "dtype": str(dtype), "numel": numel}
                        cursor = 0
                        shard_records = []
                    if (tuple(shape) != tuple(current_meta["shape"]) or dtype not in
                            (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                            or str(dtype) != current_meta["dtype"] or numel != current_meta["numel"]):
                        raise ValueError("inconsistent tile tensor metadata")
                    if (isinstance(start, bool) or not isinstance(start, int) or start != cursor
                            or isinstance(end, bool) or not isinstance(end, int)
                            or end != min(start + self.tile_numel, numel)):
                        raise ValueError("tile intervals must be contiguous and match configured tile size")
                    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                            or tensor.layout != torch.strided or tensor.ndim != 1
                            or tensor.dtype != dtype or tensor.numel() != end - start):
                        raise ValueError("tile payload metadata mismatch")
                    if not isinstance(checksum, str) or checksum != _tensor_checksum_for_disk(tensor):
                        raise RuntimeError("tile payload checksum mismatch")
                    index = len(shard_records)
                    filename = f"{key}.{index:08d}.pt"
                    target = temp_dir / filename
                    with target.open("wb") as stream:
                        torch.save(tensor.detach().contiguous(), stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    shard_records.append({"file": filename, "start": start, "end": end,
                                          "bytes": target.stat().st_size, "sha256": _sha256(target)})
                    cursor = end
                    if stage_hook is not None:
                        stage_hook("after_shard")
                if current_key is None:
                    raise ValueError("tile stream must not be empty")
                if cursor != current_meta["numel"]:
                    raise ValueError("tile stream ended before tensor coverage was complete")
                records_by_key[current_key] = {**current_meta, "shards": shard_records}

                if generation_metadata is not None:
                    if not isinstance(generation_metadata, Mapping):
                        raise TypeError("generation_metadata must be a mapping")
                    try:
                        json.dumps(generation_metadata, sort_keys=True)
                    except (TypeError, ValueError) as exc:
                        raise ValueError("generation_metadata must be JSON serializable") from exc
                manifest = {"format_version": _FORMAT_VERSION, "generation": generation,
                            "parent_generation": parent, "step": step,
                            "tile_numel": self.tile_numel, "tensors": records_by_key,
                            "generation_metadata": dict(generation_metadata or {})}
                manifest_path = temp_dir / "manifest.json"
                manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), "utf-8")
                with manifest_path.open("rb") as stream:
                    os.fsync(stream.fileno())
                if stage_hook is not None:
                    stage_hook("after_manifest")
                _fsync_dir(temp_dir)
                os.replace(temp_dir, final_dir)
                _fsync_dir(self.generations)
                if stage_hook is not None:
                    stage_hook("after_generation_rename")
                digest = _sha256(final_dir / "manifest.json")
                with pointer_tmp.open("w", encoding="utf-8") as stream:
                    json.dump({"generation": generation, "manifest_sha256": digest},
                              stream, sort_keys=True, separators=(",", ":"))
                    stream.flush()
                    os.fsync(stream.fileno())
                if stage_hook is not None:
                    stage_hook("after_current_temp")
                os.replace(pointer_tmp, self.root / "CURRENT")
                if stage_hook is not None:
                    stage_hook("after_current_replace")
                _fsync_dir(self.root)
                return generation
            except BaseException:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                if pointer_tmp.exists():
                    pointer_tmp.unlink()
                raise
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def current_generation_metadata(self) -> tuple[dict, dict]:
        """Return JSON metadata and manifest for CURRENT after digest validation."""
        current = self._read_current()
        if current is None:
            raise FileNotFoundError("no committed generation")
        generation, expected_digest = current
        path = self.generations / f"gen-{generation:020d}" / "manifest.json"
        if not path.is_file() or _sha256(path) != expected_digest:
            raise RuntimeError("committed generation manifest is missing or corrupt")
        try:
            manifest = json.loads(path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("generation manifest is unreadable") from exc
        if (not isinstance(manifest, dict) or manifest.get("format_version") != _FORMAT_VERSION
                or manifest.get("generation") != generation
                or not isinstance(manifest.get("generation_metadata", {}), dict)):
            raise RuntimeError("generation manifest metadata is invalid")
        return manifest.get("generation_metadata", {}), manifest

    def iter_current_tiles(self):
        """Yield verified CPU tiles from CURRENT without concatenating tensors.

        The consumer must restore into an isolated candidate store and install it
        only after full iterator exhaustion, because a later shard can still fail.
        """
        current = self._read_current()
        if current is None:
            raise FileNotFoundError("no committed generation")
        generation, expected_hash = current
        directory = self.generations / f"gen-{generation:020d}"
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file() or _sha256(manifest_path) != expected_hash:
            raise RuntimeError("committed generation manifest is missing or corrupt")
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("generation manifest is unreadable") from exc
        if (not isinstance(manifest, dict) or manifest.get("format_version") != _FORMAT_VERSION
                or manifest.get("generation") != generation
                or isinstance(manifest.get("tile_numel"), bool)
                or not isinstance(manifest.get("tile_numel"), int)
                or manifest["tile_numel"] != self.tile_numel
                or not isinstance(manifest.get("tensors"), dict) or not manifest["tensors"]):
            raise RuntimeError("generation manifest metadata is invalid")
        dtype_map = {"torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16,
                     "torch.float32": torch.float32, "torch.float64": torch.float64}
        for key in sorted(manifest["tensors"]):
            record = manifest["tensors"][key]
            if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key) or not isinstance(record, dict):
                raise RuntimeError("invalid tensor record")
            dtype_name, shape, numel = record.get("dtype"), record.get("shape"), record.get("numel")
            if dtype_name not in dtype_map or not isinstance(shape, list):
                raise RuntimeError("invalid tensor metadata")
            if any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape):
                raise RuntimeError("invalid tensor shape")
            expected_numel = 1
            for dim in shape:
                expected_numel *= dim
            if isinstance(numel, bool) or not isinstance(numel, int) or numel != expected_numel:
                raise RuntimeError("tensor element count mismatch")
            shards = record.get("shards")
            if not isinstance(shards, list) or not shards:
                raise RuntimeError("missing tensor shards")
            cursor = 0
            for index, shard in enumerate(shards):
                if not isinstance(shard, dict) or shard.get("start") != cursor:
                    raise RuntimeError("shard intervals are not contiguous")
                end = shard.get("end")
                filename = shard.get("file")
                if (isinstance(end, bool) or not isinstance(end, int)
                        or end != min(cursor + self.tile_numel, numel)
                        or filename != f"{key}.{index:08d}.pt"):
                    raise RuntimeError("invalid shard interval or filename")
                byte_length, checksum = shard.get("bytes"), shard.get("sha256")
                if (isinstance(byte_length, bool) or not isinstance(byte_length, int) or byte_length <= 0
                        or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
                    raise RuntimeError("invalid shard integrity metadata")
                path = directory / filename
                if (not path.is_file() or path.stat().st_size != byte_length
                        or _sha256(path) != checksum):
                    raise RuntimeError("tensor shard missing or checksum mismatch")
                try:
                    tensor = torch.load(path, map_location="cpu", weights_only=True)
                except Exception as exc:
                    raise RuntimeError("tensor shard cannot be decoded") from exc
                if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                        or tensor.dtype != dtype_map[dtype_name] or tensor.ndim != 1
                        or tensor.numel() != end - cursor):
                    raise RuntimeError("tensor shard payload metadata mismatch")
                yield {"key": key, "shape": tuple(shape), "dtype": dtype_map[dtype_name],
                       "numel": numel, "start": cursor, "end": end,
                       "tensor": tensor, "sha256": _tensor_checksum_for_disk(tensor)}
                cursor = end
            if cursor != numel:
                raise RuntimeError("tensor shard coverage mismatch")

    def publish_tiles(self, tensor_metadata: Mapping[str, Mapping], tiles, *, step: int,
                      expected_parent: int | None = None,
                      stage_hook: Callable[[str], None] | None = None) -> int:
        """Publish a sorted tile stream without assembling complete tensors in RAM.

        tensor_metadata maps each stable key to {shape, dtype, numel}. The
        tiles iterable must yield records with key/start/end/tensor in sorted
        key and contiguous offset order. Source tiles are consumed synchronously
        and may be released by the caller after each yield.
        """
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if expected_parent is not None and (
                isinstance(expected_parent, bool) or not isinstance(expected_parent, int)
                or expected_parent < 0):
            raise ValueError("expected_parent must be a non-negative integer or None")
        if stage_hook is not None and not callable(stage_hook):
            raise TypeError("stage_hook must be callable")
        if not isinstance(tensor_metadata, Mapping) or not tensor_metadata:
            raise ValueError("tensor_metadata must be a non-empty mapping")

        dtype_map = {"torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16,
                     "torch.float32": torch.float32, "torch.float64": torch.float64}
        if generation_metadata is not None:
            try:
                json.dumps(generation_metadata, sort_keys=True)
            except (TypeError, ValueError) as exc:
                raise ValueError("generation_metadata must be JSON serializable") from exc
        metadata = {}
        for key, record in tensor_metadata.items():
            if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key) or not isinstance(record, Mapping):
                raise ValueError("invalid stable tensor metadata")
            shape, dtype, numel = record.get("shape"), record.get("dtype"), record.get("numel")
            if (not isinstance(shape, (tuple, list)) or not shape
                    or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)):
                raise ValueError("invalid tensor shape metadata")
            expected_numel = 1
            for dim in shape:
                expected_numel *= dim
            dtype_name = str(dtype)
            if dtype_name not in dtype_map:
                raise TypeError("unsupported tensor dtype metadata")
            if isinstance(numel, bool) or not isinstance(numel, int) or numel != expected_numel:
                raise ValueError("tensor numel metadata mismatch")
            metadata[key] = {"shape": list(shape), "dtype": dtype_name, "numel": numel}

        lock_path = self.root / ".publish.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            current = self._read_current()
            parent = current[0] if current else None
            if expected_parent != parent:
                raise RuntimeError(f"generation conflict: expected parent {expected_parent}, current {parent}")
            existing_ids = [int(m.group(1)) for child in self.generations.iterdir()
                            if (m := _GENERATION_RE.fullmatch(child.name)) and child.is_dir()]
            generation = max(existing_ids, default=-1) + 1
            final_dir = self.generations / f"gen-{generation:020d}"
            temp_dir = Path(tempfile.mkdtemp(prefix=f".gen-{generation:020d}.",
                                             suffix=".tmp", dir=self.generations))
            pointer_tmp = self.root / f".CURRENT.{os.getpid()}.tmp"
            try:
                records = {key: [] for key in metadata}
                cursors = {key: 0 for key in metadata}
                seen_done = set()
                last_key = None
                for tile in tiles:
                    if not isinstance(tile, Mapping):
                        raise ValueError("tile stream record must be a mapping")
                    key = tile.get("key")
                    if key not in metadata or key in seen_done or (last_key is not None and key < last_key):
                        raise ValueError("tile keys must be known, unique, and sorted")
                    if key != last_key:
                        if last_key is not None:
                            seen_done.add(last_key)
                        last_key = key
                    start, end, tensor = tile.get("start"), tile.get("end"), tile.get("tensor")
                    cursor = cursors[key]
                    total = metadata[key]["numel"]
                    expected_end = min(cursor + self.tile_numel, total)
                    if (isinstance(start, bool) or not isinstance(start, int) or start != cursor
                            or isinstance(end, bool) or not isinstance(end, int) or end != expected_end):
                        raise ValueError("tile intervals must be contiguous and match disk tile size")
                    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                            or tensor.layout != torch.strided or tensor.dtype != dtype_map[metadata[key]["dtype"]]
                            or tensor.ndim != 1 or tensor.numel() != end - start or not tensor.is_contiguous()):
                        raise ValueError("tile payload must be a contiguous CPU tensor matching metadata")
                    index = len(records[key])
                    filename = f"{key}.{index:08d}.pt"
                    target = temp_dir / filename
                    with target.open("wb") as stream:
                        torch.save(tensor.detach(), stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    records[key].append({"file": filename, "start": start, "end": end,
                                         "bytes": target.stat().st_size, "sha256": _sha256(target)})
                    cursors[key] = end
                    if stage_hook is not None:
                        stage_hook("after_shard")
                if any(cursors[key] != metadata[key]["numel"] for key in metadata):
                    raise ValueError("tile stream did not cover every declared tensor")
                tensor_records = {
                    key: {**metadata[key], "shards": records[key]}
                    for key in sorted(metadata)
                }
                manifest = {"format_version": _FORMAT_VERSION, "generation": generation,
                            "parent_generation": parent, "step": step,
                            "tile_numel": self.tile_numel, "tensors": tensor_records,
                            "generation_metadata": generation_metadata or {}}
                manifest_path = temp_dir / "manifest.json"
                manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), "utf-8")
                with manifest_path.open("rb") as stream:
                    os.fsync(stream.fileno())
                if stage_hook is not None:
                    stage_hook("after_manifest")
                _fsync_dir(temp_dir)
                os.replace(temp_dir, final_dir)
                _fsync_dir(self.generations)
                if stage_hook is not None:
                    stage_hook("after_generation_rename")
                manifest_digest = _sha256(final_dir / "manifest.json")
                with pointer_tmp.open("w", encoding="utf-8") as stream:
                    json.dump({"generation": generation, "manifest_sha256": manifest_digest},
                              stream, sort_keys=True, separators=(",", ":"))
                    stream.flush()
                    os.fsync(stream.fileno())
                if stage_hook is not None:
                    stage_hook("after_current_temp")
                os.replace(pointer_tmp, self.root / "CURRENT")
                if stage_hook is not None:
                    stage_hook("after_current_replace")
                _fsync_dir(self.root)
                return generation
            except BaseException:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                if pointer_tmp.exists():
                    pointer_tmp.unlink()
                raise
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def iter_current_tiles(self):
        """Validate CURRENT and yield one decoded CPU tile at a time.

        The consumer should build an isolated candidate store and install it
        only after full iterator exhaustion. Any late checksum/decode error
        then discards only that candidate, never the live optimizer state.
        """
        current = self._read_current()
        if current is None:
            raise FileNotFoundError("no committed generation")
        generation, expected_manifest_hash = current
        directory = self.generations / f"gen-{generation:020d}"
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file() or _sha256(manifest_path) != expected_manifest_hash:
            raise RuntimeError("committed generation manifest is missing or corrupt")
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("generation manifest is unreadable") from exc
        if (not isinstance(manifest, dict) or manifest.get("format_version") != _FORMAT_VERSION
                or manifest.get("generation") != generation
                or isinstance(manifest.get("step"), bool)
                or not isinstance(manifest.get("step"), int) or manifest["step"] < 0
                or isinstance(manifest.get("tile_numel"), bool)
                or not isinstance(manifest.get("tile_numel"), int) or manifest["tile_numel"] <= 0
                or not isinstance(manifest.get("tensors"), dict) or not manifest["tensors"]):
            raise RuntimeError("generation manifest metadata is invalid")
        dtype_map = {"torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16,
                     "torch.float32": torch.float32, "torch.float64": torch.float64}
        for key in sorted(manifest["tensors"]):
            record = manifest["tensors"][key]
            if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key) or not isinstance(record, dict):
                raise RuntimeError("invalid tensor record")
            dtype_name, shape, numel = record.get("dtype"), record.get("shape"), record.get("numel")
            if (dtype_name not in dtype_map or not isinstance(shape, list)
                    or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)):
                raise RuntimeError("invalid tensor metadata")
            expected_numel = 1
            for dim in shape:
                expected_numel *= dim
            if isinstance(numel, bool) or not isinstance(numel, int) or numel != expected_numel:
                raise RuntimeError("tensor element count mismatch")
            shards = record.get("shards")
            if not isinstance(shards, list) or not shards:
                raise RuntimeError("missing tensor shards")
            cursor = 0
            for index, shard in enumerate(shards):
                if not isinstance(shard, dict) or shard.get("start") != cursor:
                    raise RuntimeError("shard intervals are not contiguous")
                end, filename = shard.get("end"), shard.get("file")
                if (isinstance(end, bool) or not isinstance(end, int) or end <= cursor or end > numel
                        or end - cursor > manifest["tile_numel"]
                        or (end < numel and end - cursor != manifest["tile_numel"])):
                    raise RuntimeError("invalid shard interval")
                if filename != f"{key}.{index:08d}.pt":
                    raise RuntimeError("invalid shard filename")
                byte_length, checksum = shard.get("bytes"), shard.get("sha256")
                if (isinstance(byte_length, bool) or not isinstance(byte_length, int) or byte_length <= 0
                        or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
                    raise RuntimeError("invalid shard integrity metadata")
                path = directory / filename
                if (not path.is_file() or path.stat().st_size != byte_length
                        or _sha256(path) != checksum):
                    raise RuntimeError("tensor shard missing or checksum mismatch")
                try:
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                except Exception as exc:
                    raise RuntimeError("tensor shard cannot be decoded") from exc
                if (not isinstance(payload, torch.Tensor) or payload.device.type != "cpu"
                        or payload.dtype != dtype_map[dtype_name] or payload.ndim != 1
                        or payload.numel() != end - cursor):
                    raise RuntimeError("tensor shard payload metadata mismatch")
                yield {"key": key, "shape": tuple(shape), "dtype": dtype_map[dtype_name],
                       "numel": numel, "start": cursor, "end": end, "tensor": payload,
                       "sha256": hashlib.sha256(bytes(payload.view(torch.uint8).untyped_storage())).hexdigest()}
                cursor = end
            if cursor != numel:
                raise RuntimeError("tensor shard coverage mismatch")

    def load_current(self) -> tuple[dict[str, torch.Tensor], dict]:
        current = self._read_current()
        if current is None:
            raise FileNotFoundError("no committed generation")
        generation, expected_manifest_hash = current
        directory = self.generations / f"gen-{generation:020d}"
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file() or _sha256(manifest_path) != expected_manifest_hash:
            raise RuntimeError("committed generation manifest is missing or corrupt")
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("generation manifest is unreadable") from exc
        if (not isinstance(manifest, dict) or manifest.get("format_version") != _FORMAT_VERSION
                or isinstance(manifest.get("generation"), bool)
                or manifest.get("generation") != generation
                or isinstance(manifest.get("step"), bool)
                or not isinstance(manifest.get("step"), int) or manifest["step"] < 0
                or isinstance(manifest.get("tile_numel"), bool)
                or not isinstance(manifest.get("tile_numel"), int) or manifest["tile_numel"] <= 0
                or not isinstance(manifest.get("tensors"), dict)
                or not manifest["tensors"]):
            raise RuntimeError("generation manifest metadata is invalid")
        parent_generation = manifest.get("parent_generation")
        if (parent_generation is not None and
                (isinstance(parent_generation, bool) or not isinstance(parent_generation, int)
                 or parent_generation < 0 or parent_generation >= generation)):
            raise RuntimeError("generation parent metadata is invalid")

        dtype_map = {"torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16,
                     "torch.float32": torch.float32, "torch.float64": torch.float64}
        result = {}
        for key, record in manifest["tensors"].items():
            if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key) or not isinstance(record, dict):
                raise RuntimeError("invalid tensor record")
            dtype_name, shape, numel = record.get("dtype"), record.get("shape"), record.get("numel")
            if dtype_name not in dtype_map or not isinstance(shape, list):
                raise RuntimeError("invalid tensor metadata")
            if any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape):
                raise RuntimeError("invalid tensor shape")
            expected_numel = 1
            for dim in shape:
                expected_numel *= dim
            if isinstance(numel, bool) or not isinstance(numel, int) or numel != expected_numel:
                raise RuntimeError("tensor element count mismatch")
            shards = record.get("shards")
            if not isinstance(shards, list) or not shards:
                raise RuntimeError("missing tensor shards")
            pieces, cursor = [], 0
            seen_files = set()
            for shard_index, shard in enumerate(shards):
                if not isinstance(shard, dict) or shard.get("start") != cursor:
                    raise RuntimeError("shard intervals are not contiguous")
                end, filename = shard.get("end"), shard.get("file")
                if isinstance(end, bool) or not isinstance(end, int) or end <= cursor or end > numel:
                    raise RuntimeError("invalid shard interval")
                if (not isinstance(filename, str) or filename != f"{key}.{shard_index:08d}.pt"
                        or filename in seen_files):
                    raise RuntimeError("invalid or duplicate shard filename")
                seen_files.add(filename)
                byte_length, checksum = shard.get("bytes"), shard.get("sha256")
                if (isinstance(byte_length, bool) or not isinstance(byte_length, int) or byte_length <= 0
                        or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum)
                        or end - cursor > manifest["tile_numel"]
                        or (end < numel and end - cursor != manifest["tile_numel"])):
                    raise RuntimeError("invalid shard integrity metadata")
                path = directory / filename
                if (not path.is_file() or path.stat().st_size != byte_length
                        or _sha256(path) != checksum):
                    raise RuntimeError("tensor shard missing or checksum mismatch")
                try:
                    piece = torch.load(path, map_location="cpu", weights_only=True)
                except Exception as exc:
                    raise RuntimeError("tensor shard cannot be decoded") from exc
                if (not isinstance(piece, torch.Tensor) or piece.device.type != "cpu"
                        or piece.dtype != dtype_map[dtype_name] or piece.ndim != 1
                        or piece.numel() != end - cursor):
                    raise RuntimeError("tensor shard payload metadata mismatch")
                pieces.append(piece)
                cursor = end
            if cursor != numel:
                raise RuntimeError("tensor shard coverage mismatch")
            result[key] = torch.cat(pieces).reshape(shape)
        return result, manifest
