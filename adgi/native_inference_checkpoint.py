"""Inference-only, weights-only checkpoint reader.

This module intentionally has no dependency on the trainer, optimizer, RNG
restore, checkpoint store, or data pipeline. It validates the complete model
state before mutating an inference model.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping

try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc

CHECKPOINT_SCHEMA = "adgi-native-transformer-checkpoint-v1"
_STABLE_STAT_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to load an ADGI inference checkpoint") from _TORCH_IMPORT_ERROR


def read_inference_checkpoint(
    path: str | os.PathLike[str], *, map_location: Any = "cpu"
) -> tuple[dict[str, Any], str]:
    """Read one stable checkpoint image and return its payload and SHA-256."""
    _require_torch()
    source = Path(path)
    with source.open("rb") as handle:
        before = os.fstat(handle.fileno())
        digest = hashlib.sha256()
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after_hash = os.fstat(handle.fileno())
        if any(getattr(before, key) != getattr(after_hash, key) for key in _STABLE_STAT_FIELDS):
            raise ValueError("checkpoint changed while computing its identity")
        handle.seek(0)
        payload = torch.load(handle, map_location=map_location, weights_only=True)
        after_load = os.fstat(handle.fileno())
        if any(getattr(before, key) != getattr(after_load, key) for key in _STABLE_STAT_FIELDS):
            raise ValueError("checkpoint changed while loading its identity")
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI checkpoint schema")
    config = payload.get("model_config")
    state = payload.get("model_state")
    training_state = payload.get("training_state", {})
    tokenizer_metadata = payload.get("tokenizer_metadata", {})
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("checkpoint model config and state must be mappings")
    if not isinstance(training_state, Mapping) or not isinstance(tokenizer_metadata, Mapping):
        raise ValueError("checkpoint inference metadata must be mappings")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError("checkpoint model state must contain named tensors only")
    return payload, digest.hexdigest()


def restore_inference_checkpoint(payload: Mapping[str, Any], model: Any) -> dict[str, Any]:
    """Preflight every model tensor, then perform one strict state restoration."""
    _require_torch()
    if not isinstance(payload, Mapping) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI checkpoint schema")
    if not hasattr(model, "config") or not callable(getattr(model, "load_state_dict", None)):
        raise TypeError("model must expose config and load_state_dict()")
    saved_config = payload.get("model_config")
    expected_config = model.config.to_dict()
    if not isinstance(saved_config, dict) or saved_config != expected_config:
        raise ValueError("checkpoint model configuration does not match inference model")
    saved = payload.get("model_state")
    if not isinstance(saved, dict):
        raise ValueError("checkpoint model_state must be a mapping")
    expected = model.state_dict()
    if set(saved) != set(expected):
        missing = sorted(set(expected) - set(saved))
        unexpected = sorted(set(saved) - set(expected))
        raise ValueError(f"checkpoint model state keys mismatch; missing={missing}, unexpected={unexpected}")
    for name, target in expected.items():
        value = saved[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"checkpoint model state entry {name!r} is not a tensor")
        if value.shape != target.shape:
            raise ValueError(f"checkpoint tensor shape mismatch for {name!r}")
        if value.layout != torch.strided:
            raise ValueError(f"checkpoint tensor layout is unsupported for {name!r}")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ValueError(f"checkpoint tensor contains non-finite values for {name!r}")
    # No model mutation occurs until the entire state has passed validation.
    model.load_state_dict(saved, strict=True)
    training_state = payload.get("training_state", {})
    tokenizer_metadata = payload.get("tokenizer_metadata", {})
    if not isinstance(training_state, Mapping) or not isinstance(tokenizer_metadata, Mapping):
        raise ValueError("checkpoint inference metadata must be mappings")
    return {
        "schema": CHECKPOINT_SCHEMA,
        "training_state": dict(training_state),
        "tokenizer_metadata": dict(tokenizer_metadata),
    }
