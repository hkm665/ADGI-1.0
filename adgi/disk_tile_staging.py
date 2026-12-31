"""Crash-conscious, quota-bounded disk staging for dirty optimizer tiles.

This is an experimental POSIX-local-filesystem primitive. The byte quota
covers serialized tile files plus the JSON index, not filesystem metadata,
temporary serialization buffers, or process RSS.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from collections.abc import Iterator, MutableMapping

import torch

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class DiskTileStagingArea(MutableMapping):
    """Persistent dirty-tile map with an explicit base-generation owner."""

    def __init__(self, root: str | os.PathLike[str], *, base_generation: int,
                 max_bytes: int):
        if isinstance(base_generation, bool) or not isinstance(base_generation, int) or base_generation < 0:
            raise ValueError("base_generation must be a non-negative integer")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "STAGING.json"
        self.max_bytes = max_bytes
        if self.index_path.exists():
            self._index = self._read_index()
            if self._index["base_generation"] != base_generation:
                raise RuntimeError("staging area belongs to a different base generation")
        else:
            self._index = {"format_version": 1, "base_generation": base_generation, "tiles": {}}
            if self._index_size() > self.max_bytes:
                raise OSError(
                    f"disk staging quota exceeded: {self._index_size()} > {self.max_bytes}"
                )
            _atomic_json(self.index_path, self._index)
        self._remove_orphans()
        if self.total_bytes > self.max_bytes:
            raise OSError(f"disk staging quota exceeded: {self.total_bytes} > {self.max_bytes}")

    @property
    def base_generation(self) -> int:
        return self._index["base_generation"]

    @property
    def total_bytes(self) -> int:
        return sum(item["bytes"] for item in self._index["tiles"].values()) + self._index_size()

    def _index_size(self) -> int:
        return len(json.dumps(self._index, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def _read_index(self) -> dict:
        try:
            value = json.loads(self.index_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("staging index is unreadable") from exc
        if (not isinstance(value, dict) or value.get("format_version") != 1
                or isinstance(value.get("base_generation"), bool)
                or not isinstance(value.get("base_generation"), int)
                or not isinstance(value.get("tiles"), dict)):
            raise RuntimeError("staging index metadata is invalid")
        for key, record in value["tiles"].items():
            if (not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key)
                    or not isinstance(record, dict)
                    or not isinstance(record.get("file"), str)
                    or Path(record["file"]).name != record["file"]
                    or not isinstance(record.get("sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                    or isinstance(record.get("bytes"), bool)
                    or not isinstance(record.get("bytes"), int) or record["bytes"] <= 0):
                raise RuntimeError("staging tile index entry is invalid")
        return value

    def _remove_orphans(self) -> None:
        known = {record["file"] for record in self._index["tiles"].values()}
        for path in self.root.iterdir():
            if path.name.endswith(".tile") and path.name not in known:
                path.unlink()
            elif path.name.startswith(".tile.") and path.name.endswith(".tmp"):
                path.unlink()

    def __len__(self) -> int:
        return len(self._index["tiles"])

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._index["tiles"]))

    def keys(self):
        return self._index["tiles"].keys()

    def __contains__(self, key: object) -> bool:
        return key in self._index["tiles"]

    def __getitem__(self, key: str) -> torch.Tensor:
        record = self._index["tiles"][key]
        path = self.root / record["file"]
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"staged tile size mismatch: {key}")
        digest = _sha256_file(path)
        if digest != record["sha256"]:
            raise RuntimeError(f"staged tile checksum mismatch: {key}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RuntimeError(f"staged tile decode failed: {key}") from exc
        if (not isinstance(payload, dict) or payload.get("key") != key
                or payload.get("base_generation") != self.base_generation
                or not isinstance(payload.get("tensor"), torch.Tensor)):
            raise RuntimeError(f"staged tile metadata mismatch: {key}")
        tensor = payload["tensor"]
        if tensor.device.type != "cpu" or tensor.layout != torch.strided or not tensor.is_contiguous():
            raise RuntimeError(f"staged tile tensor is invalid: {key}")
        return tensor

    def __setitem__(self, key: str, tensor: torch.Tensor) -> None:
        if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key):
            raise ValueError("staged tile key must be a safe stable identifier")
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or not tensor.is_contiguous()
                or tensor.numel() == 0):
            raise ValueError("staged tiles must be non-empty contiguous dense CPU tensors")
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("unsupported staged tile dtype")
        fd, temp_name = tempfile.mkstemp(prefix=".tile.", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as stream:
                torch.save({"key": key, "base_generation": self.base_generation,
                            "tensor": tensor.detach().clone()}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temp_path = Path(temp_name)
            raw_digest = _sha256_file(temp_path)
            filename = hashlib.sha256((key + raw_digest).encode("utf-8")).hexdigest() + ".tile"
            target = self.root / filename
            size = temp_path.stat().st_size
            candidate = {**self._index, "tiles": dict(self._index["tiles"])}
            old = candidate["tiles"].get(key)
            candidate["tiles"][key] = {"file": filename, "bytes": size, "sha256": raw_digest}
            total = sum(item["bytes"] for item in candidate["tiles"].values())
            total += len(json.dumps(candidate, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            if total > self.max_bytes:
                raise OSError(f"disk staging quota exceeded: {total} > {self.max_bytes}")
            target_created = not target.exists()
            if target_created:
                os.replace(temp_path, target)
            try:
                _atomic_json(self.index_path, candidate)
            except Exception:
                # A data file published before its index is an orphan. Remove
                # only a newly created file; never remove a content-addressed
                # file that may already be referenced by the previous index.
                if target_created and target.exists():
                    target.unlink()
                raise
            self._index = candidate
            if old and old["file"] != filename:
                old_path = self.root / old["file"]
                if old_path.exists():
                    old_path.unlink()
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def __delitem__(self, key: str) -> None:
        candidate = {**self._index, "tiles": dict(self._index["tiles"])}
        old = candidate["tiles"].pop(key)
        _atomic_json(self.index_path, candidate)
        self._index = candidate
        old_path = self.root / old["file"]
        if old_path.exists():
            old_path.unlink()

    def clear(self) -> None:
        candidate = {**self._index, "tiles": {}}
        _atomic_json(self.index_path, candidate)
        self._index = candidate
        for path in self.root.glob("*.tile"):
            path.unlink()

    def rebase(self, base_generation: int) -> None:
        if isinstance(base_generation, bool) or not isinstance(base_generation, int) or base_generation < 0:
            raise ValueError("base_generation must be a non-negative integer")
        if self._index["tiles"]:
            raise RuntimeError("cannot rebase a non-empty staging area")
        candidate = {**self._index, "base_generation": base_generation}
        _atomic_json(self.index_path, candidate)
        self._index = candidate

    def validate_all(self) -> None:
        for key in self:
            self[key]
