"""Training and safe checkpoint lifecycle for the ADGI-native Transformer."""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import math
import os
import tempfile
from itertools import chain
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .native_execution_profile import build_execution_profile, compare_execution_profiles

try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

CHECKPOINT_SCHEMA = "adgi-native-transformer-checkpoint-v1"


@dataclass(frozen=True)
class NativeTrainingConfig:
    epochs: int = 1
    learning_rate: float = 3e-4
    warmup_steps: int = 0
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    max_steps: Optional[int] = None
    seed: int = 17
    cognitive_state_mode: str = "pooled"
    track_update_telemetry: bool = False
    update_telemetry_max_records: int = 256

    def validate(self) -> None:
        integer_fields = (
            ("epochs", self.epochs),
            ("warmup_steps", self.warmup_steps),
            ("gradient_accumulation_steps", self.gradient_accumulation_steps),
            ("seed", self.seed),
        )
        for name, value in integer_fields:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.max_steps is not None and (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps <= 0
        ):
            raise ValueError("max_steps must be a positive integer when supplied")
        for name, value, allow_zero in (
            ("learning_rate", self.learning_rate, False),
            ("weight_decay", self.weight_decay, True),
            ("grad_clip_norm", self.grad_clip_norm, False),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or (value < 0 if allow_zero else value <= 0)
            ):
                qualifier = "non-negative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {qualifier}")
        if not isinstance(self.track_update_telemetry, bool):
            raise ValueError("track_update_telemetry must be a boolean")
        if (
            isinstance(self.update_telemetry_max_records, bool)
            or not isinstance(self.update_telemetry_max_records, int)
            or self.update_telemetry_max_records <= 0
        ):
            raise ValueError("update_telemetry_max_records must be a positive integer")
        if self.cognitive_state_mode not in ("pooled", "cross_attention"):
            raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")

def _clip_gradients_or_raise(model: Any, max_norm: float):
    """Reject non-finite gradients before clipping or mutating model parameters."""
    try:
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm, error_if_nonfinite=True
        )
    except RuntimeError as exc:
        raise FloatingPointError(
            "non-finite gradient norm; optimizer step was not applied"
        ) from exc


def _sample_parameter_snapshot(model: Any, values_per_parameter: int = 16):
    """Capture a deterministic, bounded sample for low-overhead update telemetry."""
    return [
        (parameter, parameter.detach().reshape(-1)[:values_per_parameter].clone())
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.numel() > 0
    ]


def _sampled_parameter_update(snapshot: list[tuple[Any, Any]]) -> dict[str, float]:
    delta_sq = 0.0
    parameter_sq = 0.0
    sampled_values = 0
    for parameter, before in snapshot:
        after = parameter.detach().reshape(-1)[:before.numel()]
        delta_sq += float(torch.sum((after - before).double().square()).item())
        parameter_sq += float(torch.sum(before.double().square()).item())
        sampled_values += before.numel()
    delta_norm = math.sqrt(delta_sq)
    parameter_norm = math.sqrt(parameter_sq)
    return {
        "sampled_parameter_values": sampled_values,
        "sampled_delta_norm": delta_norm,
        "sampled_parameter_norm_before": parameter_norm,
        "sampled_relative_update": delta_norm / parameter_norm if parameter_norm > 0 else 0.0,
    }


def _gradient_norm(model: Any) -> float:
    norms = [parameter.grad.detach().norm(2) for parameter in model.parameters() if parameter.grad is not None]
    if not norms:
        return 0.0
    return float(torch.stack([value.to(dtype=torch.float64) for value in norms]).norm(2).item())


def _validate_finite_model_state(model_state: Mapping[str, Any]) -> None:
    """Reject non-finite floating model tensors before checkpoint loading."""
    if not isinstance(model_state, Mapping):
        raise ValueError("checkpoint model state must be a mapping")
    for name, value in model_state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("checkpoint model state must contain named tensors")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ValueError(f"checkpoint model state contains non-finite values for {name}")


def _validate_finite_optimizer_state(optimizer_state: Mapping[str, Any]) -> None:
    """Reject corrupted numeric optimizer slots before checkpoint restoration."""
    if not isinstance(optimizer_state, Mapping):
        raise ValueError("checkpoint optimizer state must be a mapping")
    slots = optimizer_state.get("state")
    if not isinstance(slots, Mapping):
        raise ValueError("checkpoint optimizer state slots must be a mapping")

    def visit(value: Any, path: str) -> None:
        if isinstance(value, torch.Tensor):
            if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
                raise ValueError(f"checkpoint optimizer state contains non-finite tensor values at {path}")
        elif isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"checkpoint optimizer state contains non-finite numeric value at {path}")

    visit(slots, "state")


def _validate_optimizer_parameter_groups(
    optimizer_state: Mapping[str, Any], optimizer: Any
) -> None:
    """Validate restored AdamW hyperparameters before they replace live groups."""
    saved_groups = optimizer_state.get("param_groups")
    current_groups = getattr(optimizer, "param_groups", None)
    if not isinstance(saved_groups, list) or not isinstance(current_groups, list):
        raise ValueError("checkpoint optimizer parameter groups must be a list")
    if len(saved_groups) != len(current_groups):
        raise ValueError("checkpoint optimizer parameter-group count does not match")
    for index, (saved, current) in enumerate(zip(saved_groups, current_groups)):
        if not isinstance(saved, Mapping) or not isinstance(current, Mapping):
            raise ValueError(f"optimizer parameter group {index} must be a mapping")
        for key, minimum, allow_equal in (
            ("lr", 0.0, True),
            ("weight_decay", 0.0, True),
            ("eps", 0.0, False),
        ):
            value = saved.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or (float(value) < minimum if allow_equal else float(value) <= minimum)
            ):
                raise ValueError(
                    f"checkpoint optimizer parameter group {index} has invalid {key}"
                )
        betas = saved.get("betas")
        if (
            not isinstance(betas, (tuple, list)) or len(betas) != 2
            or any(
                isinstance(beta, bool) or not isinstance(beta, (int, float))
                or not math.isfinite(float(beta)) or not 0.0 <= float(beta) < 1.0
                for beta in betas
            )
        ):
            raise ValueError(
                f"checkpoint optimizer parameter group {index} has invalid betas"
            )
        for key in ("weight_decay", "betas", "eps", "amsgrad", "maximize"):
            if key in current and key in saved and saved[key] != current[key]:
                raise ValueError(
                    f"checkpoint optimizer parameter group {index} {key} "
                    "does not match the requested optimizer"
                )


def _apply_learning_rate_warmup(optimizer: Any, base_learning_rate: float, warmup_steps: int, next_step: int) -> float:
    """Apply deterministic linear warmup; the global optimizer step is checkpointed."""
    scale = 1.0 if warmup_steps == 0 else min(float(next_step) / float(warmup_steps), 1.0)
    learning_rate = float(base_learning_rate) * scale
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return learning_rate


def _validate_training_optimizer(optimizer: Any, config: NativeTrainingConfig, model: Any) -> None:
    """Keep caller-supplied optimizers consistent with the declared AdamW schedule."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("native transformer training requires a torch.optim.AdamW optimizer")
    groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, list) or not groups:
        raise ValueError("optimizer must contain at least one parameter group")
    model_parameters = {id(parameter): parameter for parameter in model.parameters()}
    required_parameter_ids = {
        identity for identity, parameter in model_parameters.items()
        if parameter.requires_grad
    }
    supplied_parameter_ids = []
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise TypeError(f"optimizer parameter group {index} must be a mapping")
        weight_decay = group.get("weight_decay", 0.0)
        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not math.isfinite(float(weight_decay))
            or float(weight_decay) != float(config.weight_decay)
        ):
            raise ValueError(
                f"optimizer parameter group {index} weight_decay does not match "
                "NativeTrainingConfig.weight_decay"
            )
        parameters = group.get("params")
        if not isinstance(parameters, (list, tuple)):
            raise TypeError(f"optimizer parameter group {index} params must be a sequence")
        for parameter in parameters:
            identity = id(parameter)
            if identity not in model_parameters:
                raise ValueError("optimizer contains a parameter not owned by the model")
            supplied_parameter_ids.append(identity)
    if len(supplied_parameter_ids) != len(set(supplied_parameter_ids)):
        raise ValueError("optimizer contains duplicate model parameters across parameter groups")
    supplied_ids = set(supplied_parameter_ids)
    missing_ids = required_parameter_ids - supplied_ids
    if missing_ids:
        raise ValueError(
            f"optimizer is missing {len(missing_ids)} trainable model parameter(s)"
        )


def _optimizer_parameter_manifest(optimizer: Any, model: Any) -> dict[str, Any]:
    """Record optimizer parameter identity and order, not only group sizes."""
    names_by_id = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    groups = []
    seen = set()
    for group_index, group in enumerate(optimizer.param_groups):
        names = []
        for parameter in group.get("params", ()):
            identity = id(parameter)
            if identity not in names_by_id:
                raise ValueError(
                    f"optimizer parameter group {group_index} contains a parameter "
                    "not owned by the model"
                )
            if identity in seen:
                raise ValueError("optimizer parameter manifest contains duplicate parameters")
            seen.add(identity)
            names.append(names_by_id[identity])
        groups.append(names)
    return {
        "schema": "adgi-optimizer-parameter-order-v1",
        "parameter_groups": groups,
    }


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ADGI native training") from _TORCH_IMPORT_ERROR


def _safe_metadata(value: Any, path: str = "metadata") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _safe_metadata(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            _safe_metadata(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} contains unsupported value type: {type(value).__name__}")


def _named_tensor_sha256(items: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(items):
        value = items[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError("parameter digest values must be tensors")
        tensor = value.detach().to("cpu").contiguous().reshape(-1)
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        byte_count = tensor.numel() * tensor.element_size()
        pointer = tensor.data_ptr()
        for offset in range(0, byte_count, 1024 * 1024):
            chunk_size = min(1024 * 1024, byte_count - offset)
            digest.update(ctypes.string_at(pointer + offset, chunk_size))
    return digest.hexdigest()


# Exact parameter-bearing segments owned by the canonical in-block LCSI reader.
# Adding a new reader parameter requires extending this allowlist and its ownership tests.
_LCSI_READER_PARAMETER_SEGMENTS = frozenset({
    "cognitive_state_proj",
    "cognitive_state_gate",
    "cognitive_state_cross_q",
    "cognitive_state_cross_k",
    "cognitive_state_cross_v",
    "cognitive_state_cross_o",
    "cognitive_state_cross_gate",
})


def _is_native_layer_lcsi_reader_name(name: str) -> bool:
    parts = name.split(".")
    return (
        len(parts) >= 3
        and parts[0] == "layers"
        and parts[1].isdigit()
        and parts[2] in _LCSI_READER_PARAMETER_SEGMENTS
    )


def _is_lcsi_reader_name(name: str) -> bool:
    return _is_native_layer_lcsi_reader_name(name) or name.startswith("lcsi.reader.")


def _is_lcsi_state_name(name: str) -> bool:
    return (
        _is_native_layer_lcsi_reader_name(name)
        or name.startswith("lcsi.reader.")
        or name.startswith("lcsi.encoder.")
        or name.startswith("cognitive_state_record_mlp.")
        or name.startswith("cognitive_state_record_norm.")
    )


def native_lcsi_parameter_manifest(model: Any) -> dict[str, list[str]]:
    """Return canonical ownership names for every LCSI parameter/state tensor."""
    _require_torch()
    named_parameters = dict(model.named_parameters())
    state_keys = set(model.state_dict())
    reader_names = sorted(name for name in named_parameters if _is_lcsi_reader_name(name))
    private_encoder_names = sorted(
        name for name in named_parameters
        if (
            name.startswith("lcsi.encoder.")
            or name.startswith("cognitive_state_record_mlp.")
            or name.startswith("cognitive_state_record_norm.")
        )
    )
    shared_embedding_names = sorted(
        name for name in named_parameters
        if name.startswith("token_embedding.") or name.startswith("context_type_embedding.")
    )
    lcsi_state_keys = sorted(key for key in state_keys if _is_lcsi_state_name(key))
    return {
        "reader_parameter_names": reader_names,
        "private_encoder_parameter_names": private_encoder_names,
        "shared_embedding_parameter_names": shared_embedding_names,
        "lcsi_state_dict_keys": lcsi_state_keys,
        "base_parameter_names": sorted(
            name for name in named_parameters
            if name not in set(reader_names) | set(private_encoder_names) | set(shared_embedding_names)
        ),
    }


def _validated_ewc_checkpoint_state(value: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Validate and detach tensor-only EWC state for restricted checkpoint IO."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("schema") != "adgi-ewc-state-v1":
        raise ValueError("unsupported continual-learning checkpoint state")
    fisher, anchor = value.get("fisher"), value.get("anchor")
    if not isinstance(fisher, Mapping) or not isinstance(anchor, Mapping) or set(fisher) != set(anchor):
        raise ValueError("EWC checkpoint state requires matching fisher and anchor mappings")
    clean_fisher, clean_anchor = {}, {}
    for name in fisher:
        if not isinstance(name, str) or not isinstance(fisher[name], torch.Tensor) or not isinstance(anchor[name], torch.Tensor):
            raise TypeError("EWC checkpoint entries must be named tensors")
        f = fisher[name].detach().float().cpu().clone()
        a = anchor[name].detach().float().cpu().clone()
        if f.shape != a.shape or not torch.isfinite(f).all().item() or (f < 0).any().item() or not torch.isfinite(a).all().item():
            raise ValueError(f"invalid EWC checkpoint tensors for {name}")
        clean_fisher[name], clean_anchor[name] = f, a
    batch_count = value.get("anchor_batch_count", 0)
    if isinstance(batch_count, bool) or not isinstance(batch_count, int) or batch_count <= 0:
        raise ValueError("EWC anchor_batch_count must be a positive integer")
    if not clean_fisher:
        raise ValueError("EWC checkpoint state must contain at least one parameter tensor")
    anchor_digest = _named_tensor_sha256(clean_anchor)
    declared_digest = value.get("anchor_sha256")
    if declared_digest is not None and declared_digest != anchor_digest:
        raise ValueError("EWC anchor SHA-256 does not match stored parameter tensors")
    return {
        "schema": "adgi-ewc-state-v1",
        "fisher": clean_fisher,
        "anchor": clean_anchor,
        "anchor_batch_count": batch_count,
        "anchor_sha256": anchor_digest,
    }


def _validated_replay_buffer_state(value: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Validate replay tensors/provenance using an isolated buffer instance."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("replay buffer checkpoint state must be a mapping")
    try:
        from .native_replay import ApprovedReplayBuffer
        max_examples = value.get("max_examples")
        max_tokens = value.get("max_tokens")
        candidate = ApprovedReplayBuffer(
            max_examples=max_examples,
            max_tokens=max_tokens,
        )
        candidate.load_state_dict(value)
    except Exception as exc:
        raise ValueError(f"invalid replay buffer checkpoint state: {exc}") from exc
    return candidate.state_dict()


def _capture_runtime_state() -> dict[str, Any]:
    """Capture framework RNG state needed to resume the next training operation."""
    _require_torch()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {
        "schema": "adgi-runtime-state-v1",
        "torch_cpu_rng_state": torch.get_rng_state().clone(),
        "torch_cuda_rng_states": [state.clone() for state in cuda_states],
    }


def _validated_runtime_state(value: Any) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("schema") != "adgi-runtime-state-v1":
        raise ValueError("checkpoint runtime_state schema is invalid")
    cpu_state = value.get("torch_cpu_rng_state")
    cuda_states = value.get("torch_cuda_rng_states")
    if not isinstance(cpu_state, torch.Tensor) or cpu_state.dtype != torch.uint8 or cpu_state.ndim != 1:
        raise ValueError("checkpoint CPU RNG state must be a one-dimensional uint8 tensor")
    if not isinstance(cuda_states, list) or any(
        not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1
        for state in cuda_states
    ):
        raise ValueError("checkpoint CUDA RNG states must be a list of one-dimensional uint8 tensors")
    return {
        "schema": "adgi-runtime-state-v1",
        "torch_cpu_rng_state": cpu_state.detach().cpu().clone(),
        "torch_cuda_rng_states": [state.detach().cpu().clone() for state in cuda_states],
    }


def _preflight_runtime_state_restore(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate RNG state against this runtime without changing global generators."""
    validated = _validated_runtime_state(value)
    if validated is None:
        raise ValueError("checkpoint runtime state is missing")
    cpu_probe = torch.Generator(device="cpu")
    cpu_probe.set_state(validated["torch_cpu_rng_state"])
    cuda_states = validated["torch_cuda_rng_states"]
    if cuda_states and not torch.cuda.is_available():
        raise ValueError("checkpoint contains CUDA RNG state but CUDA is unavailable")
    if cuda_states and len(cuda_states) != torch.cuda.device_count():
        raise ValueError("checkpoint CUDA RNG device count does not match current runtime")
    for index, state in enumerate(cuda_states):
        cuda_probe = torch.Generator(device=f"cuda:{index}")
        cuda_probe.set_state(state)
    return validated


def _restore_runtime_state(value: Mapping[str, Any]) -> None:
    validated = _preflight_runtime_state_restore(value)
    torch.set_rng_state(validated["torch_cpu_rng_state"])
    if validated["torch_cuda_rng_states"]:
        torch.cuda.set_rng_state_all(validated["torch_cuda_rng_states"])


def _validated_data_source_state(value: Any) -> Optional[dict[str, Any]]:
    """Validate a weights-only-serializable state snapshot from a stateful data source."""
    if value is None:
        return None

    def validate(item: Any, path: str) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"{path} contains a non-finite float")
            return
        if isinstance(item, torch.Tensor):
            if item.layout != torch.strided:
                raise TypeError(f"{path} tensors must use strided layout")
            return
        if isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                validate(child, f"{path}[{index}]")
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError(f"{path} keys must be strings")
                validate(child, f"{path}.{key}")
            return
        raise TypeError(f"{path} contains unsupported value type: {type(item).__name__}")

    if not isinstance(value, Mapping):
        raise TypeError("data_source_state must be a mapping")
    state = dict(value)
    validate(state, "data_source_state")
    if state.get("schema") != "adgi-data-source-state-v1":
        raise ValueError("data_source_state schema must be adgi-data-source-state-v1")
    for key in ("source_fingerprint", "sampler_fingerprint"):
        if not isinstance(state.get(key), str) or not state[key].strip():
            raise ValueError(f"data_source_state.{key} must be a non-empty string")
    for key in ("epoch", "cursor"):
        if isinstance(state.get(key), bool) or not isinstance(state.get(key), int) or state[key] < 0:
            raise ValueError(f"data_source_state.{key} must be a non-negative integer")
    return state


def _read_data_source_state(data_stateful: Any) -> Optional[dict[str, Any]]:
    if data_stateful is None:
        return None
    if not callable(getattr(data_stateful, "state_dict", None)) or not callable(
        getattr(data_stateful, "load_state_dict", None)
    ):
        raise TypeError("data_stateful must implement state_dict() and load_state_dict(state)")
    return _validated_data_source_state(data_stateful.state_dict())


def _restore_data_source_state(data_stateful: Any, saved_state: Mapping[str, Any]) -> None:
    current_state = _read_data_source_state(data_stateful)
    for key in ("schema", "source_fingerprint", "sampler_fingerprint"):
        if current_state.get(key) != saved_state.get(key):
            raise ValueError(f"data source {key} does not match checkpoint")
    data_stateful.load_state_dict(saved_state)


def _build_tokenizer_snapshot_manifest(tokenizer_metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    """Bind the exact BPE metadata payload to a redundant checkpoint-level manifest."""
    if tokenizer_metadata.get("tokenizer") != "utf8-byte-bpe-v1":
        return None
    fingerprint = tokenizer_metadata.get("fingerprint")
    vocab_size = tokenizer_metadata.get("vocab_size")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError("BPE tokenizer metadata must contain a SHA-256 fingerprint")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise ValueError("BPE tokenizer metadata must contain an integer vocab_size")
    encoded = json.dumps(
        dict(tokenizer_metadata),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "schema": "adgi-tokenizer-snapshot-manifest-v1",
        "tokenizer": "utf8-byte-bpe-v1",
        "vocab_size": vocab_size,
        "fingerprint": fingerprint,
        "metadata_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def save_native_checkpoint(
    path: str | os.PathLike[str],
    model: Any,
    *,
    optimizer: Any = None,
    training_state: Optional[Mapping[str, Any]] = None,
    tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    continual_learning_state: Optional[Mapping[str, Any]] = None,
    replay_buffer_state: Optional[Mapping[str, Any]] = None,
    execution_profile: Optional[Mapping[str, Any]] = None,
    runtime_state: Optional[Mapping[str, Any]] = None,
    data_source_state: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save model/optimizer state and safe, versioned metadata."""
    _require_torch()
    state = dict(training_state or {})
    tokenizer = dict(tokenizer_metadata or {})
    continual_state = _validated_ewc_checkpoint_state(continual_learning_state)
    replay_state = _validated_replay_buffer_state(replay_buffer_state)
    profile = dict(execution_profile) if execution_profile is not None else build_execution_profile(next(model.parameters()).device)
    runtime = _validated_runtime_state(runtime_state) if runtime_state is not None else _capture_runtime_state()
    data_state = _validated_data_source_state(data_source_state)
    compare_execution_profiles(profile, profile)
    _safe_metadata(profile, "execution_profile")
    _safe_metadata(state, "training_state")
    _safe_metadata(tokenizer, "tokenizer_metadata")
    tokenizer_snapshot_manifest = _build_tokenizer_snapshot_manifest(tokenizer)
    named_parameters = dict(model.named_parameters())
    trainability_state = {
        "schema": 1,
        "parameter_requires_grad": {
            name: bool(parameter.requires_grad)
            for name, parameter in named_parameters.items()
        },
        "training_stage": state.get("training_stage"),
        "freeze_policy": state.get("freeze_policy"),
    }
    if trainability_state["training_stage"] is not None and (
        not isinstance(trainability_state["training_stage"], str)
        or not trainability_state["training_stage"].strip()
    ):
        raise ValueError("training_state.training_stage must be a non-empty string")
    if trainability_state["freeze_policy"] is not None and not isinstance(
        trainability_state["freeze_policy"], Mapping
    ):
        raise ValueError("training_state.freeze_policy must be a mapping")
    _safe_metadata(
        {
            "training_stage": trainability_state["training_stage"],
            "freeze_policy": trainability_state["freeze_policy"],
        },
        "trainability_state",
    )
    model_state = model.state_dict()
    _validate_finite_model_state(model_state)
    optimizer_state = optimizer.state_dict() if optimizer is not None else None
    if optimizer_state is not None:
        _validate_finite_optimizer_state(optimizer_state)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "optimizer_parameter_manifest": (
            _optimizer_parameter_manifest(optimizer, model)
            if optimizer is not None else None
        ),
        "training_state": state,
        "trainability_state": trainability_state,
        "tokenizer_metadata": tokenizer,
        "tokenizer_snapshot_manifest": tokenizer_snapshot_manifest,
        "continual_learning_state": continual_state,
        "replay_buffer_state": replay_state,
        "execution_profile": profile,
        "runtime_state": runtime,
        "data_source_state": data_state,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def load_native_checkpoint(
    path: str | os.PathLike[str],
    model: Any,
    *,
    optimizer: Any = None,
    map_location: Any = "cpu",
    expected_ewc_state: Optional[Mapping[str, Any]] = None,
    require_ewc_state: bool = False,
    expected_ewc_strength: Optional[float] = None,
    expected_cognitive_state_mode: Optional[str] = None,
    allow_legacy_pooled_mode: bool = False,
    expected_replay_config: Optional[Mapping[str, Any]] = None,
    replay_buffer: Any = None,
    require_replay_state: bool = False,
    require_trainability_state: bool = False,
    expected_training_stage: Optional[str] = None,
    require_matching_execution_profile: bool = False,
    require_rng_state: bool = False,
    expected_training_config: Optional[Mapping[str, Any]] = None,
    require_data_source_state: bool = False,
    expected_data_source_identity: Optional[Mapping[str, Any]] = None,
    expected_tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    data_source_validator: Any = None,
    require_data_source_preflight: bool = False,
    allow_legacy_optimizer_parameter_order: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint using PyTorch's restricted weights-only unpickler."""
    _require_torch()
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI checkpoint schema")
    if not isinstance(allow_legacy_optimizer_parameter_order, bool):
        raise TypeError("allow_legacy_optimizer_parameter_order must be a boolean")
    if not isinstance(require_matching_execution_profile, bool):
        raise TypeError("require_matching_execution_profile must be a boolean")
    current_execution_profile = build_execution_profile(next(model.parameters()).device)
    execution_profile_compatibility = compare_execution_profiles(
        payload.get("execution_profile"), current_execution_profile
    )
    if require_matching_execution_profile and execution_profile_compatibility["status"] != "match":
        raise ValueError(
            "checkpoint execution profile does not match current runtime "
            f"(status={execution_profile_compatibility['status']}, "
            f"fields={execution_profile_compatibility['differing_fields']})"
        )
    if not isinstance(require_rng_state, bool):
        raise TypeError("require_rng_state must be a boolean")
    if not isinstance(require_data_source_state, bool):
        raise TypeError("require_data_source_state must be a boolean")
    runtime_state = _validated_runtime_state(payload.get("runtime_state"))
    if require_rng_state and runtime_state is None:
        raise ValueError("checkpoint is missing runtime RNG state")
    if runtime_state is not None:
        # Validate compatibility before any caller-owned or global state changes.
        _preflight_runtime_state_restore(runtime_state)
    if not isinstance(require_data_source_state, bool):
        raise TypeError("require_data_source_state must be a boolean")
    if not isinstance(require_data_source_preflight, bool):
        raise TypeError("require_data_source_preflight must be a boolean")
    if require_data_source_preflight and not require_data_source_state:
        raise ValueError("require_data_source_preflight requires require_data_source_state=True")
    saved_tokenizer_metadata = payload.get("tokenizer_metadata", {})
    if not isinstance(saved_tokenizer_metadata, Mapping):
        raise ValueError("checkpoint tokenizer_metadata must be a mapping")
    saved_snapshot_manifest = payload.get("tokenizer_snapshot_manifest")
    if saved_snapshot_manifest is not None:
        expected_snapshot_manifest = _build_tokenizer_snapshot_manifest(saved_tokenizer_metadata)
        if expected_snapshot_manifest is None or dict(saved_snapshot_manifest) != expected_snapshot_manifest:
            raise ValueError("checkpoint tokenizer metadata does not match its snapshot manifest")
    if expected_tokenizer_metadata is not None:
        if not isinstance(expected_tokenizer_metadata, Mapping):
            raise TypeError("expected_tokenizer_metadata must be a mapping")
        if dict(saved_tokenizer_metadata) != dict(expected_tokenizer_metadata):
            raise ValueError("checkpoint tokenizer/data metadata does not match the requested training corpus")
    if data_source_validator is not None and not callable(data_source_validator):
        raise TypeError("data_source_validator must be callable")
    if require_data_source_preflight and data_source_validator is None:
        raise ValueError("strict data-source preflight requires validate_state_dict(state)")
    data_source_state = _validated_data_source_state(payload.get("data_source_state"))
    if require_data_source_state and data_source_state is None:
        raise ValueError("checkpoint is missing data source state")
    if expected_data_source_identity is not None:
        if data_source_state is None:
            raise ValueError("checkpoint is missing data source state")
        if not isinstance(expected_data_source_identity, Mapping):
            raise TypeError("expected_data_source_identity must be a mapping")
        for key in ("schema", "source_fingerprint", "sampler_fingerprint"):
            if expected_data_source_identity.get(key) != data_source_state.get(key):
                raise ValueError(f"checkpoint data source {key} does not match requested source")
    data_source_preflight_performed = False
    if data_source_state is not None and data_source_validator is not None:
        # Provider validation is a pure, pre-mutation contract. Give it a detached
        # snapshot so an accidental edit cannot alter the checkpoint payload.
        data_source_validator(copy.deepcopy(data_source_state))
        data_source_preflight_performed = True
    expected_config = model.config.to_dict()
    saved_config = payload.get("model_config")
    model_state = payload.get("model_state")
    if not isinstance(saved_config, dict):
        raise ValueError("checkpoint model_config must be a mapping")
    if not isinstance(model_state, dict):
        raise ValueError("checkpoint model_state must be a mapping")
    _validate_finite_model_state(model_state)
    # Older checkpoints predate the optional LCSI and MoE config fields.
    # Infer architecture only from stable state-dict namespaces; fill numeric
    # MoE defaults only after identifying the dense-vs-MoE FFN family.
    defaults = type(model.config)().to_dict()
    if "enable_lcsi" not in saved_config:
        saved_has_lcsi = any(_is_lcsi_state_name(key) for key in model_state)
        saved_config = {
            **saved_config,
            "enable_lcsi": True if saved_has_lcsi else expected_config.get("enable_lcsi", False),
        }
    if "ffn_type" not in saved_config:
        saved_config = {
            **saved_config,
            "ffn_type": "moe" if any(".feed_forward.experts." in key for key in model_state)
            else "swiglu",
        }
    for key in ("moe_num_experts", "moe_top_k", "moe_aux_loss_coefficient", "moe_max_routed_tokens"):
        saved_config.setdefault(key, defaults[key])
    # max_position_embeddings is a non-parametric RoPE capacity. Old configs
    # did not store it, so infer their historical capacity from max_seq_len.
    saved_config.setdefault(
        "max_position_embeddings",
        saved_config.get("max_seq_len", defaults["max_position_embeddings"]),
    )
    saved_position_capacity = (
        saved_config["max_position_embeddings"] or saved_config["max_seq_len"]
    )
    expected_position_capacity = (
        expected_config["max_position_embeddings"] or expected_config["max_seq_len"]
    )
    saved_architecture = {
        key: value for key, value in saved_config.items()
        if key != "max_position_embeddings"
    }
    expected_architecture = {
        key: value for key, value in expected_config.items()
        if key != "max_position_embeddings"
    }
    if (
        saved_architecture != expected_architecture
        or expected_position_capacity < saved_position_capacity
    ):
        raise ValueError("checkpoint model configuration does not match target model")
    expected_state = model.state_dict()
    expected_keys = set(expected_state)
    saved_keys = set(model_state)
    missing_keys = expected_keys - saved_keys
    unexpected_keys = saved_keys - expected_keys
    # A pre-LCSI checkpoint may omit the entire LCSI set. Older LCSI
    # checkpoints may also predate the newly introduced identity-initialized
    # root typed-record encoder; allow exactly that complete new-key set to be
    # absent, but continue rejecting arbitrary partial LCSI payloads.
    lcsi_keys = set(native_lcsi_parameter_manifest(model)["lcsi_state_dict_keys"])
    typed_record_encoder_keys = {
        key for key in lcsi_keys
        if key.startswith("cognitive_state_record_mlp.")
        or key.startswith("cognitive_state_record_norm.")
    }
    legacy_lcsi_checkpoint = bool(lcsi_keys) and (
        missing_keys == lcsi_keys
        or (bool(typed_record_encoder_keys) and missing_keys == typed_record_encoder_keys)
    )
    if unexpected_keys or (missing_keys and not legacy_lcsi_checkpoint):
        raise ValueError(
            "checkpoint model parameters do not match target model "
            f"(missing={sorted(missing_keys)}, unexpected={sorted(unexpected_keys)})"
        )
    if legacy_lcsi_checkpoint:
        model_state = {
            **model_state,
            **{key: expected_state[key] for key in missing_keys},
        }
    continual_state = _validated_ewc_checkpoint_state(payload.get("continual_learning_state"))
    replay_state = _validated_replay_buffer_state(payload.get("replay_buffer_state"))
    training_metadata = payload.get("training_state", {})
    if not isinstance(training_metadata, Mapping):
        raise ValueError("checkpoint training_state must be a mapping")
    if expected_training_config is not None:
        if not isinstance(expected_training_config, Mapping):
            raise TypeError("expected_training_config must be a mapping")
        saved_training_config = training_metadata.get("training_config", {})
        if not isinstance(saved_training_config, Mapping):
            raise ValueError("checkpoint training_config must be a mapping")
        # Validate schedule compatibility before loading model weights, optimizer
        # slots, or RNG state into caller-owned objects. A rejected resume must
        # leave the caller's live training state untouched.
        for field in (
            "learning_rate",
            "weight_decay",
            "warmup_steps",
            "gradient_accumulation_steps",
            "grad_clip_norm",
        ):
            if field not in expected_training_config:
                continue
            if field not in saved_training_config:
                raise ValueError(
                    f"checkpoint training_config is missing {field} required to validate the requested schedule"
                )
            if saved_training_config[field] != expected_training_config[field]:
                raise ValueError(
                    f"checkpoint {field} does not match requested training schedule"
                )
    if not isinstance(require_trainability_state, bool):
        raise TypeError("require_trainability_state must be a boolean")
    if expected_training_stage is not None and (
        not isinstance(expected_training_stage, str) or not expected_training_stage.strip()
    ):
        raise ValueError("expected_training_stage must be a non-empty string")
    saved_trainability = payload.get("trainability_state")
    current_trainability = {
        name: bool(parameter.requires_grad)
        for name, parameter in model.named_parameters()
    }
    if saved_trainability is None:
        if require_trainability_state or expected_training_stage is not None:
            raise ValueError("checkpoint is missing parameter trainability state")
        effective_trainability = current_trainability
        trainability_state_restored = False
        trainability_state_partially_restored = False
        saved_training_stage = None
        saved_freeze_policy = None
    else:
        if not isinstance(saved_trainability, Mapping) or saved_trainability.get("schema") != 1:
            raise ValueError("checkpoint trainability_state schema is invalid")
        saved_parameter_flags = saved_trainability.get("parameter_requires_grad")
        if not isinstance(saved_parameter_flags, Mapping):
            raise ValueError("checkpoint parameter_requires_grad must be a mapping")
        expected_parameter_names = set(current_trainability)
        saved_parameter_names = set(saved_parameter_flags)
        missing_trainability_names = expected_parameter_names - saved_parameter_names
        unexpected_trainability_names = saved_parameter_names - expected_parameter_names
        # A legacy dense checkpoint may be loaded into a target with newly added
        # LCSI parameters. Those parameters have no saved trainability flags;
        # preserve the caller's explicit policy for exactly that known extension.
        lcsi_manifest = native_lcsi_parameter_manifest(model)
        legacy_lcsi_parameter_names = (
            set(lcsi_manifest["reader_parameter_names"])
            | set(lcsi_manifest["private_encoder_parameter_names"])
        )
        expected_missing_lcsi_trainability = (
            expected_parameter_names & legacy_lcsi_parameter_names
        ) - saved_parameter_names
        partial_legacy_trainability = (
            legacy_lcsi_checkpoint
            and missing_trainability_names == expected_missing_lcsi_trainability
            and missing_trainability_names.issubset(missing_keys)
            and not unexpected_trainability_names
        )
        if (
            missing_trainability_names or unexpected_trainability_names
        ) and not partial_legacy_trainability:
            raise ValueError(
                "checkpoint trainability parameter names do not match target model "
                f"(missing={sorted(missing_trainability_names)}, "
                f"unexpected={sorted(unexpected_trainability_names)})"
            )
        if partial_legacy_trainability and (
            require_trainability_state or expected_training_stage is not None
        ):
            raise ValueError(
                "checkpoint trainability state is incomplete for newly added LCSI parameters"
            )
        if any(type(value) is not bool for value in saved_parameter_flags.values()):
            raise ValueError("checkpoint parameter_requires_grad values must be booleans")
        saved_training_stage = saved_trainability.get("training_stage")
        if saved_training_stage is not None and (
            not isinstance(saved_training_stage, str) or not saved_training_stage.strip()
        ):
            raise ValueError("checkpoint training_stage must be a non-empty string")
        saved_freeze_policy = saved_trainability.get("freeze_policy")
        if saved_freeze_policy is not None and not isinstance(saved_freeze_policy, Mapping):
            raise ValueError("checkpoint freeze_policy must be a mapping")
        _safe_metadata(
            {"training_stage": saved_training_stage, "freeze_policy": saved_freeze_policy},
            "trainability_state",
        )
        if expected_training_stage is not None and saved_training_stage != expected_training_stage:
            raise ValueError("checkpoint training_stage does not match requested stage")
        # Trainability is a training-resume contract, not an inference
        # property. Without an optimizer or an explicit strict-resume request,
        # preserve the caller's model policy rather than freezing an inference
        # model according to the checkpoint's former training stage.
        apply_trainability_state = (
            optimizer is not None
            or require_trainability_state
            or expected_training_stage is not None
        )
        effective_trainability = (
            {
                name: saved_parameter_flags[name] if name in saved_parameter_flags
                else current_trainability[name]
                for name in current_trainability
            }
            if apply_trainability_state else current_trainability
        )
        trainability_state_restored = (
            apply_trainability_state and not partial_legacy_trainability
        )
        trainability_state_partially_restored = (
            apply_trainability_state and partial_legacy_trainability
        )
    # Partial snapshots are valid for inference/evaluation, but must never be
    # mistaken for resumable training state. Reject before mutating model or
    # optimizer objects supplied by the caller.
    if optimizer is not None and training_metadata.get("resume_supported") is False:
        raise ValueError(
            "checkpoint is an inference-only partial snapshot and cannot resume training"
        )
    if not isinstance(require_ewc_state, bool):
        raise TypeError("require_ewc_state must be a boolean")
    if expected_cognitive_state_mode is not None:
        if expected_cognitive_state_mode not in ("pooled", "cross_attention"):
            raise ValueError("expected_cognitive_state_mode is invalid")
        if not isinstance(allow_legacy_pooled_mode, bool):
            raise TypeError("allow_legacy_pooled_mode must be a boolean")
        saved_training_config = training_metadata.get("training_config")
        if saved_training_config is not None and not isinstance(saved_training_config, Mapping):
            raise ValueError("checkpoint training_config must be a mapping to verify cognitive_state_mode")
        has_saved_mode = (
            isinstance(saved_training_config, Mapping)
            and "cognitive_state_mode" in saved_training_config
        )
        if not has_saved_mode:
            if expected_cognitive_state_mode != "pooled" or not allow_legacy_pooled_mode:
                raise ValueError("checkpoint is missing training_config.cognitive_state_mode required to verify reader mode")
            # Explicit compatibility escape hatch: legacy checkpoints predate
            # cross-attention and may be interpreted as pooled only.
            saved_mode = "pooled"
        else:
            saved_mode = saved_training_config["cognitive_state_mode"]
        if saved_mode not in ("pooled", "cross_attention"):
            raise ValueError("checkpoint cognitive_state_mode is invalid")
        if saved_mode != expected_cognitive_state_mode:
            raise ValueError("checkpoint cognitive_state_mode does not match requested training mode")
    if expected_ewc_strength is not None:
        if (
            isinstance(expected_ewc_strength, bool)
            or not isinstance(expected_ewc_strength, (int, float))
            or not math.isfinite(float(expected_ewc_strength))
            or expected_ewc_strength < 0
        ):
            raise ValueError("expected_ewc_strength must be a finite non-negative number")
        continual_metadata = training_metadata.get("continual_learning", {})
        expected_method = "ewc-diagonal-fisher" if expected_ewc_strength > 0 else "disabled"
        if not isinstance(continual_metadata, Mapping) or continual_metadata.get("method", "disabled") != expected_method:
            raise ValueError("checkpoint continual-learning method does not match requested run")
        if float(continual_metadata.get("strength", 0.0)) != float(expected_ewc_strength):
            raise ValueError("checkpoint EWC strength does not match requested run")
    if not isinstance(require_replay_state, bool):
        raise TypeError("require_replay_state must be a boolean")
    if expected_replay_config is not None:
        if not isinstance(expected_replay_config, Mapping):
            raise TypeError("expected_replay_config must be a mapping")
        saved_replay = training_metadata.get(
            "replay", {"samples_per_epoch": 0, "seed": 0}
        )
        if not isinstance(saved_replay, Mapping):
            raise ValueError("checkpoint replay metadata must be a mapping")
        for key, expected_value in expected_replay_config.items():
            if saved_replay.get(key) != expected_value:
                raise ValueError(f"checkpoint replay {key} does not match requested run")
        if saved_replay.get("samples_per_epoch", 0) > 0:
            if saved_replay.get("epoch_cursor") != training_metadata.get("completed_epochs"):
                raise ValueError("checkpoint replay epoch cursor does not match completed training epochs")
    if require_replay_state and replay_buffer is None:
        raise ValueError("replay_buffer is required to resume replay training")
    if require_replay_state and replay_state is None:
        raise ValueError("resume checkpoint is missing approved replay buffer state")
    if replay_state is not None and replay_buffer is not None:
        if (
            replay_buffer.max_examples != replay_state["max_examples"]
            or replay_buffer.max_tokens != replay_state["max_tokens"]
        ):
            raise ValueError("replay buffer capacity does not match checkpoint state")
    if require_ewc_state:
        continual_metadata = training_metadata.get("continual_learning", {})
        if (
            not isinstance(continual_metadata, Mapping)
            or continual_metadata.get("method") != "ewc-diagonal-fisher"
        ):
            raise ValueError("resume checkpoint does not record an active EWC run")
        if continual_state is None:
            raise ValueError("resume checkpoint is missing its EWC consolidation state")
    if continual_state is not None and (require_ewc_state or expected_ewc_state is not None):
        target_parameters = {
            name: parameter for name, parameter in model.named_parameters()
            if effective_trainability[name]
        }
        if set(target_parameters) != set(continual_state["fisher"]):
            raise ValueError("EWC checkpoint parameter names do not match target model")
        for name, parameter in target_parameters.items():
            if (
                continual_state["fisher"][name].shape != parameter.shape
                or continual_state["anchor"][name].shape != parameter.shape
            ):
                raise ValueError(f"EWC checkpoint tensor shape does not match target model for {name}")
    if expected_ewc_state is not None and continual_state is None:
        raise ValueError("resume checkpoint is missing EWC consolidation state required by expected_ewc_state")
    if expected_ewc_state is not None:
        expected_clean = _validated_ewc_checkpoint_state(expected_ewc_state)
        if expected_clean is None or set(expected_clean["fisher"]) != set(continual_state["fisher"]):
            raise ValueError("supplied EWC state differs from the checkpoint consolidation state")
        for key in continual_state["fisher"]:
            if not torch.equal(expected_clean["fisher"][key], continual_state["fisher"][key]):
                raise ValueError("supplied EWC state differs from the checkpoint consolidation state")
            if not torch.equal(expected_clean["anchor"][key], continual_state["anchor"][key]):
                raise ValueError("supplied EWC state differs from the checkpoint consolidation state")
    # Preflight optimizer restoration before mutating the model or caller-owned
    # optimizer. A malformed/mismatched optimizer payload must fail atomically.
    optimizer_state = payload.get("optimizer_state")
    if optimizer is not None and not legacy_lcsi_checkpoint:
        if not isinstance(optimizer_state, dict):
            raise ValueError("checkpoint does not contain optimizer state")
        current_optimizer_manifest = _optimizer_parameter_manifest(optimizer, model)
        saved_optimizer_manifest = payload.get("optimizer_parameter_manifest")
        if saved_optimizer_manifest is None:
            # A legacy checkpoint cannot prove the parameter order used when its
            # optimizer slots were saved. Canonical order on the receiving side
            # does not establish the historical order; require an explicit opt-in.
            canonical_names = [name for name, _ in model.named_parameters()]
            if not allow_legacy_optimizer_parameter_order:
                raise ValueError(
                    "legacy checkpoint has no optimizer parameter identity manifest; "
                    "set allow_legacy_optimizer_parameter_order=True only when the "
                    "checkpoint's original optimizer order is independently known"
                )
            if current_optimizer_manifest["parameter_groups"] != [canonical_names]:
                raise ValueError(
                    "legacy optimizer restoration requires the canonical single-group "
                    "model parameter order"
                )
        elif (
            not isinstance(saved_optimizer_manifest, Mapping)
            or saved_optimizer_manifest.get("schema") != "adgi-optimizer-parameter-order-v1"
            or saved_optimizer_manifest != current_optimizer_manifest
        ):
            raise ValueError(
                "checkpoint optimizer parameter identity/order does not match the requested optimizer"
            )
        _validate_finite_optimizer_state(optimizer_state)
        _validate_optimizer_parameter_groups(optimizer_state, optimizer)
        optimizer_probe = copy.deepcopy(optimizer)
        optimizer_probe.load_state_dict(optimizer_state)

    model.load_state_dict(model_state, strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(effective_trainability[name])
    optimizer_state_restored = False
    if optimizer is not None and not legacy_lcsi_checkpoint:
        optimizer.load_state_dict(optimizer_state)
        optimizer_state_restored = True
    rng_state_restored = runtime_state is not None
    if runtime_state is not None:
        _restore_runtime_state(runtime_state)
    if replay_state is not None and replay_buffer is not None:
        replay_buffer.load_state_dict(replay_state)
    # Adding LCSI changes optimizer parameter-group positions. A pre-LCSI
    # optimizer state cannot be mapped safely; keep the caller's fresh optimizer.
    return {
        "training_state": payload.get("training_state", {}),
        "tokenizer_metadata": payload.get("tokenizer_metadata", {}),
        "schema": payload["schema"],
        "optimizer_state_restored": optimizer_state_restored,
        "trainability_state_restored": trainability_state_restored,
        "trainability_state_partially_restored": trainability_state_partially_restored,
        "training_stage": saved_training_stage,
        "freeze_policy": saved_freeze_policy,
        "legacy_lcsi_checkpoint": legacy_lcsi_checkpoint,
        "continual_learning_state": continual_state,
        "replay_buffer_state": replay_state,
        "execution_profile_compatibility": execution_profile_compatibility,
        "rng_state_restored": rng_state_restored,
        "data_source_state": data_source_state,
        "data_source_preflight_performed": data_source_preflight_performed,
        "runtime_state": runtime_state,
    }


def _prepare_batch(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    if not isinstance(batch, Mapping) or "input_ids" not in batch:
        raise TypeError("each training batch must be a mapping containing input_ids")
    prepared = {}
    allowed = {
        "input_ids", "attention_mask", "labels",
        "context_input_ids", "context_type_ids", "context_attention_mask",
        "cognitive_state_vectors", "cognitive_state_mask",
        "cognitive_state_input_ids", "cognitive_state_type_ids",
        "cognitive_state_attention_mask", "cognitive_state_mode",
    }
    unknown = set(batch) - allowed
    if unknown:
        raise ValueError(f"unsupported batch fields: {sorted(unknown)}")
    for key, value in batch.items():
        if key == "cognitive_state_mode":
            if not isinstance(value, str) or value not in ("pooled", "cross_attention"):
                raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
            prepared[key] = value
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"batch field {key} must be a torch.Tensor")
        prepared[key] = value.to(device)
    record_keys = {
        "cognitive_state_input_ids", "cognitive_state_type_ids",
        "cognitive_state_attention_mask",
    }
    present_record_keys = record_keys.intersection(prepared)
    has_vectors = "cognitive_state_vectors" in prepared
    if present_record_keys and present_record_keys != record_keys:
        raise ValueError("cognitive state token records require all three tensors")
    if present_record_keys and has_vectors:
        raise ValueError("cannot mix cognitive state token records and pre-encoded vectors")
    has_state = bool(present_record_keys) or has_vectors
    if "cognitive_state_mask" in prepared and not has_vectors:
        raise ValueError("cognitive_state_mask requires cognitive_state_vectors")
    if "cognitive_state_mode" in prepared and not has_state:
        raise ValueError("cognitive_state_mode requires cognitive state inputs (typed records or pre-encoded vectors)")
    if "labels" not in prepared:
        prepared["labels"] = prepared["input_ids"]
    return prepared



def configure_native_lcsi_trainability(
    model: Any,
    *,
    train_base: bool = False,
    train_shared_state_embeddings: bool = False,
    train_lora_adapters: bool = False,
    train_moe_parameters: bool = False,
) -> dict[str, Any]:
    """Freeze the Native backbone and expose LCSI readers plus typed-record encoder.

    The learned record-level encoder is private LCSI state. Token and context-type
    embeddings remain shared with the backbone and stay frozen in adapter-only
    mode unless train_shared_state_embeddings=True is explicitly requested.
    """
    _require_torch()
    if (
        not isinstance(train_base, bool)
        or not isinstance(train_shared_state_embeddings, bool)
        or not isinstance(train_lora_adapters, bool)
        or not isinstance(train_moe_parameters, bool)
    ):
        raise TypeError("trainability flags must be booleans")
    if not getattr(getattr(model, "config", None), "enable_lcsi", False):
        raise ValueError("Native LCSI must be enabled in the model config")
    manifest = native_lcsi_parameter_manifest(model)
    reader_names = set(manifest["reader_parameter_names"])
    encoder_names = set(manifest["private_encoder_parameter_names"])
    shared_names = set(manifest["shared_embedding_parameter_names"])
    reader_parameters = []
    encoder_parameters = []
    shared_embedding_parameters = []
    lora_parameters = []
    moe_parameters = []
    for name, parameter in model.named_parameters():
        is_reader = name in reader_names
        is_encoder = name in encoder_names
        is_shared_embedding = name in shared_names
        is_lora = name.endswith(".lora_A") or name.endswith(".lora_B")
        is_moe = ".feed_forward.router." in name or ".feed_forward.experts." in name
        parameter.requires_grad_(
            train_base or is_reader or is_encoder
            or (train_shared_state_embeddings and is_shared_embedding)
            or (train_lora_adapters and is_lora)
            or (train_moe_parameters and is_moe)
        )
        if is_reader:
            reader_parameters.append(parameter)
        elif is_encoder:
            encoder_parameters.append(parameter)
        elif is_shared_embedding:
            shared_embedding_parameters.append(parameter)
        elif is_lora:
            lora_parameters.append(parameter)
        elif is_moe:
            moe_parameters.append(parameter)
    if not reader_parameters and not encoder_parameters:
        raise ValueError("enabled Native LCSI model has no recognized reader or encoder parameters")
    if train_lora_adapters and not lora_parameters:
        raise ValueError("train_lora_adapters was requested but no LoRA parameters were found")
    if train_moe_parameters and not moe_parameters:
        raise ValueError("train_moe_parameters was requested but no MoE router/expert parameters were found")
    return {
        "reader_parameters": sum(parameter.numel() for parameter in reader_parameters),
        "private_encoder_parameters": sum(parameter.numel() for parameter in encoder_parameters),
        "shared_embedding_parameters": sum(parameter.numel() for parameter in shared_embedding_parameters),
        "lora_adapter_parameters": sum(parameter.numel() for parameter in lora_parameters),
        "moe_parameters": sum(parameter.numel() for parameter in moe_parameters),
        "moe_parameter_names": sorted(
            name for name, _ in model.named_parameters()
            if ".feed_forward.router." in name or ".feed_forward.experts." in name
        ),
        "reader_parameter_names": manifest["reader_parameter_names"],
        "private_encoder_parameter_names": manifest["private_encoder_parameter_names"],
        "shared_embedding_parameter_names": manifest["shared_embedding_parameter_names"],
        "lora_adapter_parameter_names": sorted(
            name for name, _ in model.named_parameters()
            if name.endswith(".lora_A") or name.endswith(".lora_B")
        ),
        "base_parameter_names": manifest["base_parameter_names"],
        "lcsi_state_dict_keys": manifest["lcsi_state_dict_keys"],
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "frozen_parameters": sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad),
        "base_trainable": int(train_base),
        "shared_state_embeddings_trainable": int(train_shared_state_embeddings),
    }

def evaluate_native_transformer(
    model: Any,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: Any = None,
    cognitive_state_mode: Optional[str] = None,
) -> dict[str, float | int]:
    """Evaluate mean next-token loss without changing the caller's train/eval mode."""
    _require_torch()
    if device is None:
        device = next(model.parameters()).device
    if cognitive_state_mode is not None and cognitive_state_mode not in ("pooled", "cross_attention"):
        raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
    was_training = model.training
    # Validation iterators (notably PyTorch DataLoader with no private generator)
    # may consume the process-global RNG when they are created, even with
    # num_workers=0 and shuffle=False. Keep evaluation observational: it must not
    # perturb the stochastic training stream or the RNG snapshot in a checkpoint.
    runtime_state = _capture_runtime_state()
    model.eval()
    total_language_model_loss = 0.0
    total_objective_loss = 0.0
    total_moe_aux_loss = 0.0
    total_tokens = 0
    count = 0
    try:
        with torch.no_grad():
            for batch in batches:
                evaluation_batch = (
                    {key: value for key, value in batch.items() if key != "data_provenance"}
                    if isinstance(batch, Mapping) and "data_provenance" in batch else batch
                )
                prepared = _prepare_batch(evaluation_batch, device)
                has_state = any(key in prepared for key in (
                    "cognitive_state_vectors", "cognitive_state_input_ids",
                ))
                if has_state and cognitive_state_mode is not None:
                    batch_mode = prepared.get("cognitive_state_mode", cognitive_state_mode)
                    if batch_mode != cognitive_state_mode:
                        raise ValueError("evaluation batch LCSI mode does not match requested mode")
                    prepared["cognitive_state_mode"] = cognitive_state_mode
                output = model(**prepared)
                language_model_loss = output.get("language_model_loss")
                objective_loss = output.get("loss")
                moe_aux_loss = output.get("moe_aux_loss")
                if (
                    language_model_loss is None
                    or objective_loss is None
                    or not torch.isfinite(language_model_loss).item()
                    or not torch.isfinite(objective_loss).item()
                    or (moe_aux_loss is not None and not torch.isfinite(moe_aux_loss).item())
                ):
                    raise FloatingPointError("evaluation produced a missing or non-finite loss")
                token_count = int(output.get("loss_token_count", 0))
                if token_count <= 0:
                    raise ValueError("evaluation batch has no valid next-token targets")
                total_language_model_loss += float(language_model_loss.item()) * token_count
                total_objective_loss += float(objective_loss.item()) * token_count
                if moe_aux_loss is not None:
                    total_moe_aux_loss += float(moe_aux_loss.item()) * token_count
                total_tokens += token_count
                count += 1
    finally:
        # Restore RNG even when validation raises, then restore the caller's mode.
        _restore_runtime_state(runtime_state)
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation batches must not be empty")
    return {
        # "loss" is the pure next-token cross-entropy used for perplexity and
        # language-quality comparisons. Keep the auxiliary training objective
        # separate so MoE router regularization cannot masquerade as LM loss.
        "loss": total_language_model_loss / total_tokens,
        "objective_loss": total_objective_loss / total_tokens,
        "moe_aux_loss": total_moe_aux_loss / total_tokens,
        "batch_count": count,
        "target_token_count": total_tokens,
    }


def train_native_transformer(
    model: Any,
    train_batches: Optional[Iterable[Mapping[str, Any]]],
    *,
    train_batch_factory: Optional[Any] = None,
    config: NativeTrainingConfig = NativeTrainingConfig(),
    validation_batches: Optional[Iterable[Mapping[str, Any]]] = None,
    optimizer: Any = None,
    checkpoint_path: Optional[str | os.PathLike[str]] = None,
    best_checkpoint_path: Optional[str | os.PathLike[str]] = None,
    checkpoint_callback: Optional[Any] = None,
    resume_from: Optional[str | os.PathLike[str]] = None,
    tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    device: Any = None,
    ewc_state: Optional[Mapping[str, Any]] = None,
    ewc_strength: float = 0.0,
    replay_buffer: Any = None,
    replay_count: int = 0,
    replay_seed: int = 0,
    require_matching_execution_profile: bool = False,
    require_rng_state: bool = False,
    data_stateful: Any = None,
    require_data_source_state: bool = False,
    require_data_source_preflight: bool = False,
) -> dict[str, Any]:
    """Train with AdamW, accumulation, clipping, validation and resumable checkpoints.

    Batches must be re-iterable when epochs > 1. Checkpoints are written at epoch
    boundaries, so resume starts at the next complete epoch.
    """
    _require_torch()
    config.validate()
    if checkpoint_callback is not None and not callable(checkpoint_callback):
        raise TypeError("checkpoint_callback must be callable")
    if best_checkpoint_path is not None and checkpoint_path is not None:
        if Path(best_checkpoint_path).resolve() == Path(checkpoint_path).resolve():
            raise ValueError("best_checkpoint_path must differ from checkpoint_path")
    if not isinstance(require_rng_state, bool):
        raise TypeError("require_rng_state must be a boolean")
    if not isinstance(require_data_source_state, bool):
        raise TypeError("require_data_source_state must be a boolean")
    if not isinstance(require_data_source_preflight, bool):
        raise TypeError("require_data_source_preflight must be a boolean")
    if require_data_source_preflight and not require_data_source_state:
        raise ValueError("require_data_source_preflight requires require_data_source_state=True")
    if data_stateful is not None and (
        not callable(getattr(data_stateful, "state_dict", None))
        or not callable(getattr(data_stateful, "load_state_dict", None))
    ):
        raise TypeError("data_stateful must implement state_dict() and load_state_dict(state)")
    if require_data_source_state and data_stateful is None:
        raise ValueError("require_data_source_state requires a stateful data source")
    if train_batch_factory is not None:
        if not callable(train_batch_factory):
            raise TypeError("train_batch_factory must be callable")
        if data_stateful is None:
            raise ValueError("train_batch_factory requires data_stateful")
    elif train_batches is None:
        raise ValueError("train_batches is required when train_batch_factory is not supplied")
    data_source_validator = (
        getattr(data_stateful, "validate_state_dict", None)
        if data_stateful is not None else None
    )
    if require_data_source_preflight and not callable(data_source_validator):
        raise ValueError(
            "require_data_source_preflight requires data_stateful.validate_state_dict(state)"
        )
    if (
        isinstance(ewc_strength, bool) or not isinstance(ewc_strength, (int, float))
        or not math.isfinite(float(ewc_strength)) or ewc_strength < 0
    ):
        raise ValueError("ewc_strength must be a finite non-negative number")
    if ewc_strength > 0 and ewc_state is None and resume_from is None:
        raise ValueError("ewc_state is required when starting a new EWC run")
    if isinstance(replay_count, bool) or not isinstance(replay_count, int) or replay_count < 0:
        raise ValueError("replay_count must be a non-negative integer")
    if isinstance(replay_seed, bool) or not isinstance(replay_seed, int):
        raise ValueError("replay_seed must be an integer")
    if replay_count > 0:
        if replay_buffer is None or not all(hasattr(replay_buffer, name) for name in (
            "sample", "state_dict", "load_state_dict", "max_examples", "max_tokens",
        )):
            raise ValueError("replay_buffer is required when replay_count is positive")
        if len(replay_buffer) == 0 and resume_from is None:
            raise ValueError("replay_buffer must contain approved examples when starting replay training")
    if device is None:
        device = next(model.parameters()).device
    model.to(device)
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    _validate_training_optimizer(optimizer, config, model)
    execution_profile_compatibility = None
    if resume_from is not None:
        current_data_source_state = _read_data_source_state(data_stateful)
        expected_data_source_identity = (
            {key: current_data_source_state[key] for key in (
                "schema", "source_fingerprint", "sampler_fingerprint",
            )}
            if current_data_source_state is not None else None
        )
        restored = load_native_checkpoint(
            resume_from, model, optimizer=optimizer, map_location=device,
            expected_ewc_state=ewc_state if ewc_strength > 0 else None,
            require_ewc_state=ewc_strength > 0,
            expected_ewc_strength=ewc_strength,
            expected_cognitive_state_mode=config.cognitive_state_mode,
            allow_legacy_pooled_mode=(config.cognitive_state_mode == "pooled"),
            expected_replay_config={"samples_per_epoch": replay_count, "seed": replay_seed},
            replay_buffer=replay_buffer,
            require_replay_state=replay_count > 0,
            require_matching_execution_profile=require_matching_execution_profile,
            require_rng_state=require_rng_state,
            expected_training_config=asdict(config),
            require_data_source_state=require_data_source_state,
            expected_data_source_identity=expected_data_source_identity,
            expected_tokenizer_metadata=tokenizer_metadata,
            data_source_validator=data_source_validator,
            require_data_source_preflight=require_data_source_preflight,
        )
        execution_profile_compatibility = restored["execution_profile_compatibility"]
        rng_state_restored = restored["rng_state_restored"]
        data_state = restored["data_source_state"]
        data_source_state_restored = False
        data_source_preflight_performed = restored["data_source_preflight_performed"]
        if data_state is not None and data_stateful is not None:
            restored_rng_snapshot = _capture_runtime_state() if rng_state_restored else None
            _restore_data_source_state(data_stateful, data_state)
            if restored_rng_snapshot is not None:
                _restore_runtime_state(restored_rng_snapshot)
            data_source_state_restored = True
        elif require_data_source_state:
            raise ValueError("a stateful data source is required to restore checkpoint data state")
        prior_state = restored["training_state"]
        prior_cl = prior_state.get("continual_learning", {})
        expected_method = "ewc-diagonal-fisher" if ewc_strength > 0 else "disabled"
        if not isinstance(prior_cl, Mapping) or prior_cl.get("method", "disabled") != expected_method:
            raise ValueError("checkpoint continual-learning method does not match requested run")
        if ewc_strength > 0:
            if float(prior_cl.get("strength", -1.0)) != float(ewc_strength):
                raise ValueError("checkpoint EWC strength does not match requested run")
            if ewc_state is None:
                ewc_state = restored.get("continual_learning_state")
                if ewc_state is None:
                    raise ValueError("resume checkpoint is missing its EWC consolidation state")
        saved_config = prior_state.get("training_config", {})
        if isinstance(saved_config, Mapping) and saved_config:
            if saved_config.get("cognitive_state_mode", "pooled") != config.cognitive_state_mode:
                raise ValueError("checkpoint cognitive_state_mode does not match requested training mode")
            schedule_fields = (
                "learning_rate",
                "weight_decay",
                "warmup_steps",
                "gradient_accumulation_steps",
                "grad_clip_norm",
            )
            for field in schedule_fields:
                if field in saved_config and saved_config[field] != getattr(config, field):
                    raise ValueError(
                        f"checkpoint {field} does not match requested training schedule"
                    )
        start_epoch = int(prior_state.get("completed_epochs", 0))
        global_step = int(prior_state.get("global_step", 0))
        history = list(prior_state.get("history", []))
        prior_best = [
            (float(item["validation"]["loss"]), int(item["epoch"]))
            for item in history
            if isinstance(item, Mapping)
            and isinstance(item.get("validation"), Mapping)
            and isinstance(item["validation"].get("loss"), (int, float))
            and math.isfinite(float(item["validation"]["loss"]))
        ]
        best_validation_loss, best_validation_epoch = (
            min(prior_best, key=lambda item: item[0])
            if prior_best else (math.inf, None)
        )
        best_checkpoint_written = (
            best_checkpoint_path is not None and Path(best_checkpoint_path).is_file()
        )
        if best_checkpoint_path is not None and prior_best and not best_checkpoint_written:
            raise ValueError(
                "resume history contains a prior best validation checkpoint, "
                "but its weights file is missing; refusing to report an incomplete best model"
            )
        if best_checkpoint_written and prior_best:
            try:
                best_payload = torch.load(
                    best_checkpoint_path, map_location="cpu", weights_only=True
                )
                best_state = best_payload.get("training_state", {})
                best_meta = best_state.get("best_validation", {})
                best_file_epoch = best_state.get("completed_epochs")
                best_file_loss = best_meta.get("loss")
                best_file_best_epoch = best_meta.get("epoch")
            except Exception as exc:
                raise ValueError(
                    "resume best-validation checkpoint is unreadable or invalid"
                ) from exc
            if (
                not isinstance(best_payload, Mapping)
                or best_payload.get("schema") != CHECKPOINT_SCHEMA
                or best_file_epoch != best_validation_epoch
                or best_file_best_epoch != best_validation_epoch
                or not isinstance(best_file_loss, (int, float))
                or not math.isfinite(float(best_file_loss))
                or not math.isclose(
                    float(best_file_loss), best_validation_loss,
                    rel_tol=0.0, abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "resume best-validation checkpoint does not match the historical "
                    "best epoch and loss; refusing to continue with stale best weights"
                )
    else:
        torch.manual_seed(config.seed)
        rng_state_restored = False
        data_source_state_restored = False
        data_source_preflight_performed = False
        start_epoch = 0
        global_step = 0
        history = []
        best_validation_loss = math.inf
        best_validation_epoch = None
        best_checkpoint_written = False
    if config.epochs + start_epoch <= start_epoch:
        raise ValueError("no training epochs requested")
    if train_batch_factory is None and config.epochs > 1 and iter(train_batches) is train_batches:
        raise TypeError("train_batches must be re-iterable when epochs > 1")

    model.train()
    stop = config.max_steps is not None and global_step >= config.max_steps
    checkpoint_written_at_stop = False
    for epoch_index in range(start_epoch, start_epoch + config.epochs):
        if stop:
            break
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        pending_target_tokens = 0
        stop_after_epoch = False
        epoch_loss_sum = 0.0
        epoch_language_model_loss_sum = 0.0
        epoch_target_tokens = 0
        epoch_moe_aux_loss = 0.0
        epoch_ewc_penalty = 0.0
        batch_count = 0
        current_batch_count = 0
        replay_batches = []
        if replay_count > 0:
            replay_samples = replay_buffer.sample(
                replay_count, seed=replay_seed + epoch_index
            )
            for sample in replay_samples:
                replay_batches.append({
                    key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
                    for key, value in sample["example"].items()
                })
        replay_batch_count = 0
        learning_rate_history = []
        update_telemetry = []
        pending_dialogue_target_tokens = {}
        epoch_dialogue_target_tokens = {}
        update_telemetry_summary = {
            "update_count": 0,
            "total_effective_target_tokens": 0,
            "partial_accumulation_update_count": 0,
            "dialogue_count": 0,
            "dialogue_target_tokens_top": [],
            "metrics": {},
        }
        epoch_train_batches = (
            train_batch_factory(data_stateful)
            if train_batch_factory is not None else train_batches
        )
        if epoch_train_batches is None or not hasattr(epoch_train_batches, "__iter__"):
            raise TypeError("train_batch_factory must return an iterable for each epoch")
        # A factory is invoked once per epoch, so a one-shot iterator is valid:
        # freshness is guaranteed by the per-epoch factory call itself.
        batch_iterator = iter(chain(
            ((False, item) for item in epoch_train_batches),
            ((True, item) for item in replay_batches),
        ))
        def apply_optimizer_update(*, partial: bool) -> None:
            nonlocal global_step, pending, pending_target_tokens, pending_dialogue_target_tokens
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(pending_target_tokens)
            pre_clip_norm = _clip_gradients_or_raise(model, config.grad_clip_norm)
            learning_rate = _apply_learning_rate_warmup(
                optimizer, config.learning_rate, config.warmup_steps, global_step + 1
            )
            if config.track_update_telemetry:
                post_clip_norm = _gradient_norm(model)
                parameter_snapshot = _sample_parameter_snapshot(model)
                update_tokens = pending_target_tokens
                update_microbatches = pending
                dialogue_contributions = (
                    dict(sorted(pending_dialogue_target_tokens.items()))
                    if config.track_update_telemetry else {}
                )
                optimizer.step()
                sample_metrics = _sampled_parameter_update(parameter_snapshot)
                telemetry_record = {
                    "global_step": global_step + 1,
                    "effective_target_tokens": update_tokens,
                    "microbatch_count": update_microbatches,
                    "partial_accumulation_group": partial,
                    "learning_rate": learning_rate,
                    "grad_norm_pre_clip": float(pre_clip_norm.item()),
                    "grad_norm_post_clip": post_clip_norm,
                    "dialogue_count": len(dialogue_contributions),
                    "dialogue_target_tokens": dialogue_contributions,
                    **sample_metrics,
                }
                update_telemetry_summary["update_count"] += 1
                update_telemetry_summary["total_effective_target_tokens"] += update_tokens
                update_telemetry_summary["partial_accumulation_update_count"] += int(partial)
                for metric_name in (
                    "effective_target_tokens", "microbatch_count", "learning_rate",
                    "grad_norm_pre_clip", "grad_norm_post_clip",
                    "sampled_delta_norm", "sampled_parameter_norm_before",
                    "sampled_relative_update",
                ):
                    metric_value = float(telemetry_record[metric_name])
                    stats = update_telemetry_summary["metrics"].setdefault(
                        metric_name, {"min": metric_value, "max": metric_value, "sum": 0.0}
                    )
                    stats["min"] = min(stats["min"], metric_value)
                    stats["max"] = max(stats["max"], metric_value)
                    stats["sum"] += metric_value
                if config.track_update_telemetry:
                    for dialogue_id, token_count in dialogue_contributions.items():
                        epoch_dialogue_target_tokens[dialogue_id] = (
                            epoch_dialogue_target_tokens.get(dialogue_id, 0) + token_count
                        )
                if len(update_telemetry) < config.update_telemetry_max_records:
                    update_telemetry.append(telemetry_record)
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            pending = 0
            pending_target_tokens = 0
            pending_dialogue_target_tokens = {}

        iterator_sentinel = object()
        current_item = next(batch_iterator, iterator_sentinel)
        while current_item is not iterator_sentinel:
            is_replay_batch, batch = current_item
            batch_provenance = batch.get("data_provenance") if isinstance(batch, Mapping) else None
            model_batch = (
                {key: value for key, value in batch.items() if key != "data_provenance"}
                if batch_provenance is not None else batch
            )
            prepared = _prepare_batch(model_batch, device)
            has_state = any(key in prepared for key in (
                "cognitive_state_vectors", "cognitive_state_input_ids",
            ))
            if has_state:
                batch_mode = prepared.get("cognitive_state_mode", config.cognitive_state_mode)
                if batch_mode != config.cognitive_state_mode:
                    raise ValueError("training batch LCSI mode does not match NativeTrainingConfig")
                prepared["cognitive_state_mode"] = config.cognitive_state_mode
            output = model(**prepared)
            loss = output.get("loss")
            if loss is None or not torch.isfinite(loss).item():
                raise FloatingPointError("training produced a missing or non-finite loss")
            target_tokens = int(output.get("loss_token_count", 0))
            if target_tokens <= 0:
                raise ValueError("training batch has no valid next-token targets")
            language_model_loss = output.get("language_model_loss", loss)
            moe_aux_loss = output.get("moe_aux_loss")
            validated_dialogue_tokens = {}
            if batch_provenance is not None:
                if not isinstance(batch_provenance, (list, tuple)):
                    raise TypeError("data_provenance must be a sequence of per-window mappings")
                provenance_target_tokens = 0
                for item in batch_provenance:
                    if not isinstance(item, Mapping):
                        raise TypeError("each data_provenance item must be a mapping")
                    dialogue_id = item.get("dialogue_id")
                    item_tokens = item.get("supervised_target_tokens")
                    if not isinstance(dialogue_id, str) or not dialogue_id:
                        raise ValueError("data_provenance dialogue_id must be a non-empty string")
                    if isinstance(item_tokens, bool) or not isinstance(item_tokens, int) or item_tokens <= 0:
                        raise ValueError("data_provenance supervised_target_tokens must be positive")
                    provenance_target_tokens += item_tokens
                    if config.track_update_telemetry:
                        validated_dialogue_tokens[dialogue_id] = (
                            validated_dialogue_tokens.get(dialogue_id, 0) + item_tokens
                        )
                if provenance_target_tokens != target_tokens:
                    # A previous microbatch in this accumulation group may already
                    # have contributed gradients. Discard the whole incomplete group
                    # before rejecting this batch so callers cannot reuse stale grads.
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    pending_target_tokens = 0
                    pending_dialogue_target_tokens.clear()
                    raise ValueError(
                        "data_provenance target-token total does not match model loss_token_count"
                    )
            penalty = torch.zeros((), device=loss.device, dtype=loss.dtype)
            if ewc_strength > 0:
                from .native_continual_learning import ewc_penalty
                penalty = ewc_penalty(model, ewc_state, strength=ewc_strength)
                loss = loss + penalty
            (loss * target_tokens).backward()
            pending += 1
            pending_target_tokens += target_tokens
            if config.track_update_telemetry:
                for dialogue_id, item_tokens in validated_dialogue_tokens.items():
                    pending_dialogue_target_tokens[dialogue_id] = (
                        pending_dialogue_target_tokens.get(dialogue_id, 0) + item_tokens
                    )
            batch_count += 1
            if is_replay_batch:
                replay_batch_count += 1
            else:
                current_batch_count += 1
            epoch_loss_sum += float(loss.detach().item()) * target_tokens
            epoch_language_model_loss_sum += float(language_model_loss.detach().item()) * target_tokens
            epoch_target_tokens += target_tokens
            if moe_aux_loss is not None:
                epoch_moe_aux_loss += float(moe_aux_loss.detach().item()) * target_tokens
            epoch_ewc_penalty += float(penalty.detach().item()) * target_tokens
            if pending == config.gradient_accumulation_steps:
                apply_optimizer_update(partial=False)
                learning_rate_history.append(float(optimizer.param_groups[0]["lr"]))
                if config.max_steps is not None and global_step >= config.max_steps:
                    # Probe iterator exhaustion only after the completed update.
                    # This distinguishes a true epoch boundary from a mid-epoch
                    # stop without training or checkpointing an extra batch.
                    next_item = next(batch_iterator, iterator_sentinel)
                    if next_item is iterator_sentinel:
                        stop_after_epoch = True
                    else:
                        stop = True
                    break
            current_item = next(batch_iterator, iterator_sentinel)
        if pending:
            if pending_target_tokens <= 0:
                raise ValueError("gradient accumulation has no valid next-token targets")
            apply_optimizer_update(partial=True)
            learning_rate_history.append(float(optimizer.param_groups[0]["lr"]))
            if config.max_steps is not None and global_step >= config.max_steps:
                stop_after_epoch = True
        if batch_count == 0:
            raise ValueError("training batches must not be empty")
        # A max_steps stop can interrupt the epoch and replay stream. Do not
        # advance the epoch/replay cursor or write a checkpoint that would
        # falsely claim the partial epoch was completed.
        if stop:
            break
        record: dict[str, Any] = {
            "epoch": epoch_index + 1,
            "train_loss": epoch_loss_sum / epoch_target_tokens,
            "language_model_loss": epoch_language_model_loss_sum / epoch_target_tokens,
            "target_token_count": epoch_target_tokens,
            # Keep auxiliary objective metrics on the same valid-target-token
            # weighting basis as train_loss/language_model_loss.
            "moe_aux_loss": epoch_moe_aux_loss / epoch_target_tokens,
            "ewc_penalty": epoch_ewc_penalty / epoch_target_tokens,
            "batch_count": batch_count,
            "current_batch_count": current_batch_count,
            "replay_batch_count": replay_batch_count,
            "global_step": global_step,
            "learning_rate_history": learning_rate_history,
            **({
                "update_telemetry": update_telemetry,
                "update_telemetry_summary": {
                    **update_telemetry_summary,
                    "dialogue_count": len(epoch_dialogue_target_tokens),
                    "dialogue_target_tokens_top": [
                        {"dialogue_id": dialogue_id, "target_tokens": token_count}
                        for dialogue_id, token_count in sorted(
                            epoch_dialogue_target_tokens.items(), key=lambda item: (-item[1], item[0])
                        )[:20]
                    ],
                    "trace_record_limit": config.update_telemetry_max_records,
                    "trace_records_truncated": update_telemetry_summary["update_count"] > len(update_telemetry),
                    "metrics": {
                        name: {
                            **stats,
                            "mean": stats["sum"] / update_telemetry_summary["update_count"],
                        }
                        for name, stats in update_telemetry_summary["metrics"].items()
                    },
                },
            } if config.track_update_telemetry else {}),
        }
        exposure_reader = getattr(data_stateful, "epoch_stats", None)
        if callable(exposure_reader):
            exposure = exposure_reader()
            if exposure is not None:
                record["data_exposure"] = exposure
        is_new_best = False
        if validation_batches is not None:
            record["validation"] = evaluate_native_transformer(
                model, validation_batches, device=device,
                cognitive_state_mode=config.cognitive_state_mode,
            )
            model.train()
            validation_loss = float(record["validation"]["loss"])
            if not math.isfinite(validation_loss):
                raise ValueError("validation loss is non-finite; refusing to checkpoint this epoch")
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_validation_epoch = epoch_index + 1
                is_new_best = True
        history.append(record)
        checkpoint_training_state = {
            "completed_epochs": epoch_index + 1,
            "global_step": global_step,
            "history": history,
            "best_validation": {
                "loss": best_validation_loss if math.isfinite(best_validation_loss) else None,
                "epoch": best_validation_epoch,
            },
            "training_config": asdict(config),
            "continual_learning": {
                "method": "ewc-diagonal-fisher" if ewc_strength > 0 else "disabled",
                "strength": float(ewc_strength),
                "state_schema": ewc_state.get("schema") if ewc_strength > 0 else None,
            },
            "replay": {
                "samples_per_epoch": replay_count,
                "seed": replay_seed,
                "epoch_cursor": epoch_index + 1,
            },
        }
        checkpoint_replay_state = (
            replay_buffer.state_dict() if replay_buffer is not None else None
        )
        checkpoint_data_source_state = _read_data_source_state(data_stateful)
        checkpoint_ewc_state = ewc_state if ewc_strength > 0 else None
        if checkpoint_path is not None:
            save_native_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                training_state=checkpoint_training_state,
                tokenizer_metadata=tokenizer_metadata,
                continual_learning_state=checkpoint_ewc_state,
                replay_buffer_state=checkpoint_replay_state,
                data_source_state=checkpoint_data_source_state,
            )
        if best_checkpoint_path is not None and is_new_best:
            save_native_checkpoint(
                best_checkpoint_path,
                model,
                optimizer=optimizer,
                training_state=checkpoint_training_state,
                tokenizer_metadata=tokenizer_metadata,
                continual_learning_state=checkpoint_ewc_state,
                replay_buffer_state=checkpoint_replay_state,
                data_source_state=checkpoint_data_source_state,
            )
            best_checkpoint_written = True
        if checkpoint_callback is not None:
            checkpoint_callback(
                model=model,
                optimizer=optimizer,
                training_state=checkpoint_training_state,
                tokenizer_metadata=tokenizer_metadata,
                continual_learning_state=checkpoint_ewc_state,
                replay_buffer_state=checkpoint_replay_state,
                data_source_state=checkpoint_data_source_state,
            )
        if stop_after_epoch:
            stop = True
            checkpoint_written_at_stop = (
                checkpoint_path is not None or checkpoint_callback is not None
            )
            break
        if stop:
            break
    return {
        "global_step": global_step,
        "completed_epochs": len(history),
        "history": history,
        "best_validation_loss": (
            best_validation_loss if math.isfinite(best_validation_loss) else None
        ),
        "best_validation_epoch": best_validation_epoch,
        "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_written else None,
        "model": model,
        "optimizer": optimizer,
        "stopped_at_max_steps": stop,
        "checkpoint_may_be_stale": bool(
            stop and not checkpoint_written_at_stop
            and (checkpoint_path is not None or checkpoint_callback is not None)
        ),
        "execution_profile_compatibility": execution_profile_compatibility,
        "rng_state_restored": rng_state_restored,
        "data_source_state_restored": data_source_state_restored,
        "data_source_preflight_performed": data_source_preflight_performed,
    }
