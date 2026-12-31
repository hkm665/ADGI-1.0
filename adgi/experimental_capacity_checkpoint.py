"""Versioned checkpoint helpers for the isolated dynamic-capacity mechanics pilot.

These helpers do not replace ADGI's native checkpoint format and are not wired
into training. They provide a narrow, testable contract for router/basis and
optimizer state round-trips before native checkpoint integration is designed.
"""
from __future__ import annotations

import copy
from pathlib import Path
from collections.abc import Mapping

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc

CHECKPOINT_SCHEMA = "adgi-dynamic-capacity-pilot-checkpoint-v1"


def _validate_config(config):
    if not isinstance(config, Mapping):
        raise TypeError("routing_config must be a mapping")
    required = {
        "representation_width",
        "capacity_levels",
        "temperature",
        "routing_rule",
        "gradient_estimator",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"routing_config missing required keys: {sorted(missing)}")
    width = config["representation_width"]
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0 or width % 4:
        raise ValueError("representation_width must be positive and divisible by four")
    expected_levels = [width // 4, width // 2, 3 * width // 4]
    if list(config["capacity_levels"]) != expected_levels:
        raise ValueError("capacity_levels do not match representation_width")
    temperature = config["temperature"]
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError("temperature must be positive")
    if config["routing_rule"] != "stable_rank_quota_v1":
        raise ValueError("unsupported routing_rule")
    if config["gradient_estimator"] != "straight_through_v1":
        raise ValueError("unsupported gradient_estimator")
    return dict(config)


def save_capacity_pilot_checkpoint(path, model, optimizer, *, routing_config, step, rng_state=None):
    """Save model/router, optimizer, routing manifest, step, and optional RNG state."""
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    config = _validate_config(routing_config)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "routing_config": config,
        "step": step,
        "model_state": copy.deepcopy(model.state_dict()),
        "optimizer_state": copy.deepcopy(optimizer.state_dict()),
        "rng_state": torch.get_rng_state() if rng_state is None else rng_state.clone(),
    }
    torch.save(payload, Path(path))


def restore_capacity_pilot_checkpoint(path, model, optimizer, *, expected_routing_config):
    """Preflight restore into deep-copied candidate objects; never mutate live inputs."""
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    expected = _validate_config(expected_routing_config)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported dynamic-capacity checkpoint schema")
    saved_config = _validate_config(payload.get("routing_config"))
    if saved_config != expected:
        raise ValueError("routing configuration differs from checkpoint")
    step = payload.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint step is invalid")
    candidate_model, candidate_optimizer = copy.deepcopy((model, optimizer))
    try:
        candidate_model.load_state_dict(payload["model_state"], strict=True)
        candidate_optimizer.load_state_dict(payload["optimizer_state"])
    except Exception as exc:
        raise ValueError(f"unable to restore dynamic-capacity checkpoint: {exc}") from exc
    rng_state = payload.get("rng_state")
    if not isinstance(rng_state, torch.Tensor) or rng_state.dtype != torch.uint8:
        raise ValueError("checkpoint RNG state is invalid")
    return {
        "model": candidate_model,
        "optimizer": candidate_optimizer,
        "step": step,
        "rng_state": rng_state.clone(),
        "routing_config": saved_config,
    }
