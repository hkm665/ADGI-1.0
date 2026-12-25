"""Inference-only, weights-only checkpoint reader with no-mutation preflight."""
from __future__ import annotations
import hashlib, os
from pathlib import Path
from typing import Any, Mapping
try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc
CHECKPOINT_SCHEMA = "adgi-native-transformer-checkpoint-v1"
_STABLE_STAT_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required to load an ADGI inference checkpoint") from _TORCH_IMPORT_ERROR
def validate_inference_checkpoint_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate all provider-consumed metadata before any model mutation."""
    if not isinstance(payload, Mapping) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI checkpoint schema")
    config, state = payload.get("model_config"), payload.get("model_state")
    training_state, tokenizer_metadata = payload.get("training_state", {}), payload.get("tokenizer_metadata", {})
    if not isinstance(config, Mapping) or not isinstance(state, Mapping):
        raise ValueError("checkpoint model config and state must be mappings")
    if not isinstance(training_state, Mapping) or not isinstance(tokenizer_metadata, Mapping):
        raise ValueError("checkpoint inference metadata must be mappings")
    training_config = training_state.get("training_config", {})
    if not isinstance(training_config, Mapping):
        raise ValueError("checkpoint training_config must be a mapping")
    cognitive_mode = training_config.get("cognitive_state_mode", "pooled")
    if cognitive_mode not in ("pooled", "cross_attention"):
        raise ValueError("checkpoint cognitive_state_mode is unsupported")
    if cognitive_mode == "cross_attention" and not bool(config.get("enable_lcsi", False)):
        raise ValueError("cross_attention checkpoint mode requires an LCSI-enabled model")
    model_version = training_state.get("model_version")
    if model_version is not None and (not isinstance(model_version, str) or not model_version.strip()):
        raise ValueError("checkpoint model_version must be a non-empty string")
    from .native_semantic_prompt import SUPPORTED_SEMANTIC_FRAME_PROMPTS, SEMANTIC_FRAME_PROMPT_V1
    prompt_version = tokenizer_metadata.get("prompt_contract_version", SEMANTIC_FRAME_PROMPT_V1)
    if not isinstance(prompt_version, str) or prompt_version not in SUPPORTED_SEMANTIC_FRAME_PROMPTS:
        raise ValueError("checkpoint prompt contract is unsupported")
    tokenizer_name = tokenizer_metadata.get("tokenizer")
    if tokenizer_name in (None, "utf8-byte-v1"):
        vocab_size = 260
    elif tokenizer_name == "utf8-byte-bpe-v1":
        from .native_tokenizer import ByteBPETokenizer
        vocab_size = ByteBPETokenizer.from_metadata(tokenizer_metadata).vocab_size
    else:
        raise ValueError(f"checkpoint tokenizer is unsupported: {tokenizer_name!r}")
    if config.get("vocab_size") != vocab_size:
        raise ValueError("checkpoint model vocabulary does not match tokenizer metadata")
    return {"training_state": dict(training_state), "training_config": dict(training_config),
            "tokenizer_metadata": dict(tokenizer_metadata), "prompt_contract_version": prompt_version,
            "tokenizer_name": tokenizer_name, "cognitive_state_mode": cognitive_mode,
            "model_version": model_version}
def read_inference_checkpoint(path: str | os.PathLike[str], *, map_location: Any = "cpu"):
    _require_torch()
    with Path(path).open("rb") as handle:
        before = os.fstat(handle.fileno()); digest = hashlib.sha256()
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk: break
            digest.update(chunk)
        after_hash = os.fstat(handle.fileno())
        if any(getattr(before, k) != getattr(after_hash, k) for k in _STABLE_STAT_FIELDS):
            raise ValueError("checkpoint changed while computing its identity")
        handle.seek(0); payload = torch.load(handle, map_location=map_location, weights_only=True)
        after_load = os.fstat(handle.fileno())
        if any(getattr(before, k) != getattr(after_load, k) for k in _STABLE_STAT_FIELDS):
            raise ValueError("checkpoint changed while loading its identity")
    validate_inference_checkpoint_metadata(payload)
    if any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in payload["model_state"].items()):
        raise ValueError("checkpoint model state must contain named tensors only")
    return payload, digest.hexdigest()
def restore_inference_checkpoint(payload: Mapping[str, Any], model: Any) -> dict[str, Any]:
    _require_torch()
    metadata = validate_inference_checkpoint_metadata(payload)
    if not hasattr(model, "config") or not callable(getattr(model, "load_state_dict", None)):
        raise TypeError("model must expose config and load_state_dict()")
    saved_config = dict(payload["model_config"])
    # Backward-compatible migration: absence of the selector means the
    # historical all-layer LCSI topology, never an implicit sparse topology.
    saved_config.setdefault("lcsi_layer_indices", None)
    if saved_config != model.config.to_dict():
        raise ValueError("checkpoint model configuration does not match inference model")
    saved, expected = payload["model_state"], model.state_dict()
    if set(saved) != set(expected):
        missing, unexpected = sorted(set(expected)-set(saved)), sorted(set(saved)-set(expected))
        raise ValueError(f"checkpoint model state keys mismatch; missing={missing}, unexpected={unexpected}")
    for name, target in expected.items():
        value = saved[name]
        if not isinstance(value, torch.Tensor): raise TypeError(f"checkpoint model state entry {name!r} is not a tensor")
        if value.shape != target.shape: raise ValueError(f"checkpoint tensor shape mismatch for {name!r}")
        if value.layout != torch.strided: raise ValueError(f"checkpoint tensor layout is unsupported for {name!r}")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ValueError(f"checkpoint tensor contains non-finite values for {name!r}")
    # All metadata and all tensors are valid before the only mutation point.
    model.load_state_dict(saved, strict=True)
    return {"schema": CHECKPOINT_SCHEMA, **metadata}
