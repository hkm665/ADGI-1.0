"""Portable, weights_only-safe RNG snapshots for resumable ADGI training.

The snapshot is deliberately separate from model/optimizer state. Callers should
capture it at the same transaction boundary as their checkpoint and restore it
only after validating the checkpoint identity.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised in no-torch installs
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

RNG_STATE_SCHEMA = "adgi-training-rng-state-v1"


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ADGI RNG snapshots") from _TORCH_IMPORT_ERROR


def _numpy_state() -> dict[str, Any] | None:
    try:
        import numpy as np
    except ImportError:
        return None
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "algorithm": str(name),
        "keys": [int(value) for value in keys.tolist()],
        "position": int(position),
        "has_gaussian": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _validate_numpy_state(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("numpy RNG state must be a mapping or None")
    required = {"algorithm", "keys", "position", "has_gaussian", "cached_gaussian"}
    if set(value) != required:
        raise ValueError("numpy RNG state has an invalid field set")
    if value["algorithm"] != "MT19937":
        raise ValueError("unsupported NumPy RNG algorithm")
    keys = value["keys"]
    if not isinstance(keys, list) or len(keys) != 624 or any(
        isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 0xFFFFFFFF
        for item in keys
    ):
        raise ValueError("NumPy MT19937 keys must contain 624 uint32 values")
    position = value["position"]
    has_gaussian = value["has_gaussian"]
    cached = value["cached_gaussian"]
    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position <= 624:
        raise ValueError("NumPy RNG position is invalid")
    if isinstance(has_gaussian, bool) or has_gaussian not in (0, 1):
        raise ValueError("NumPy RNG gaussian flag is invalid")
    if isinstance(cached, bool) or not isinstance(cached, (int, float)) or not math.isfinite(float(cached)):
        raise ValueError("NumPy RNG cached gaussian must be finite")
    return dict(value)


def validate_training_rng_state(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a snapshot without mutating any process-global RNG."""
    _require_torch()
    if not isinstance(value, Mapping) or value.get("schema") != RNG_STATE_SCHEMA:
        raise ValueError("unsupported ADGI training RNG state schema")
    required = {"schema", "python_random_state", "torch_cpu_rng_state", "torch_cuda_rng_states", "numpy_random_state"}
    if set(value) != required:
        raise ValueError("ADGI training RNG state has an invalid field set")
    python_state = value["python_random_state"]
    if not isinstance(python_state, (tuple, list)) or len(python_state) != 3:
        raise ValueError("Python RNG state is malformed")
    if not isinstance(value["torch_cpu_rng_state"], torch.Tensor):
        raise TypeError("Torch CPU RNG state must be a tensor")
    cpu_state = value["torch_cpu_rng_state"].detach().cpu().clone()
    if cpu_state.dtype != torch.uint8 or cpu_state.ndim != 1 or cpu_state.numel() == 0:
        raise ValueError("Torch CPU RNG state must be a non-empty uint8 vector")
    cuda_states = value["torch_cuda_rng_states"]
    if not isinstance(cuda_states, list) or any(not isinstance(item, torch.Tensor) for item in cuda_states):
        raise TypeError("Torch CUDA RNG states must be a list of tensors")
    clean_cuda = []
    for item in cuda_states:
        item = item.detach().cpu().clone()
        if item.dtype != torch.uint8 or item.ndim != 1 or item.numel() == 0:
            raise ValueError("Torch CUDA RNG states must be non-empty uint8 vectors")
        clean_cuda.append(item)
    # Exercise each state against an isolated generator before any process-global
    # state is changed. This catches malformed payloads during checkpoint preflight.
    try:
        random.Random().setstate(tuple(python_state))
        torch.Generator(device="cpu").set_state(cpu_state)
    except Exception as exc:
        raise ValueError(f"invalid Python/Torch CPU RNG state: {exc}") from exc
    if clean_cuda:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(clean_cuda):
            raise RuntimeError("checkpoint CUDA RNG topology does not match the current runtime")
        for index, state in enumerate(clean_cuda):
            try:
                torch.Generator(device=f"cuda:{index}").set_state(state)
            except Exception as exc:
                raise ValueError(f"invalid Torch CUDA RNG state for device {index}: {exc}") from exc
    numpy_state = _validate_numpy_state(value["numpy_random_state"])
    if numpy_state is not None:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("checkpoint contains NumPy RNG state but NumPy is unavailable") from exc
        try:
            np.random.RandomState().set_state((
                numpy_state["algorithm"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                numpy_state["position"],
                numpy_state["has_gaussian"],
                numpy_state["cached_gaussian"],
            ))
        except Exception as exc:
            raise ValueError(f"invalid NumPy RNG state: {exc}") from exc
    return {
        "schema": RNG_STATE_SCHEMA,
        "python_random_state": tuple(python_state),
        "torch_cpu_rng_state": cpu_state,
        "torch_cuda_rng_states": clean_cuda,
        "numpy_random_state": numpy_state,
    }


def capture_training_rng_state(*, include_cuda: bool = True) -> dict[str, Any]:
    """Capture Python, optional NumPy, Torch CPU and available CUDA RNG states."""
    _require_torch()
    cuda_states = torch.cuda.get_rng_state_all() if include_cuda and torch.cuda.is_available() else []
    snapshot = {
        "schema": RNG_STATE_SCHEMA,
        "python_random_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state().cpu().clone(),
        "torch_cuda_rng_states": [state.cpu().clone() for state in cuda_states],
        "numpy_random_state": _numpy_state(),
    }
    return validate_training_rng_state(snapshot)


def restore_training_rng_state(value: Mapping[str, Any]) -> dict[str, Any]:
    """Restore a validated snapshot; CUDA topology mismatches fail before mutation."""
    _require_torch()
    clean = validate_training_rng_state(value)
    cuda_states = clean["torch_cuda_rng_states"]
    if cuda_states:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(cuda_states):
            raise RuntimeError("checkpoint CUDA RNG topology does not match the current runtime")
    numpy_state = clean["numpy_random_state"]
    numpy_module = None
    if numpy_state is not None:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("checkpoint contains NumPy RNG state but NumPy is unavailable") from exc
        numpy_module = np
    # All schema/type/topology checks happen before the first global RNG mutation.
    random.setstate(clean["python_random_state"])
    torch.set_rng_state(clean["torch_cpu_rng_state"])
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)
    if numpy_module is not None:
        state = numpy_state
        numpy_module.random.set_state((
            state["algorithm"],
            numpy_module.asarray(state["keys"], dtype=numpy_module.uint32),
            state["position"],
            state["has_gaussian"],
            state["cached_gaussian"],
        ))
    return {
        "python_restored": True,
        "torch_cpu_restored": True,
        "torch_cuda_devices_restored": len(cuda_states),
        "numpy_restored": numpy_state is not None,
    }
