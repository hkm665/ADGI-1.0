"""Training and safe checkpoint lifecycle for the ADGI-native Transformer."""
from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import tempfile
from itertools import chain, islice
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


def _capture_runtime_state() -> dict[str, Any]:
    """Capture Python and Torch RNG state for deterministic epoch-boundary resume."""
    _require_torch()
    return {
        "schema": "adgi-runtime-rng-v1",
        "python_random_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state().clone(),
        "torch_cuda_rng_states": (
            [item.clone() for item in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available() else []
        ),
    }


def _validate_runtime_state(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != "adgi-runtime-rng-v1":
        raise ValueError("checkpoint runtime RNG state is missing or malformed")
    python_state = value.get("python_random_state")
    cpu_state = value.get("torch_cpu_rng_state")
    cuda_states = value.get("torch_cuda_rng_states", [])
    if not isinstance(python_state, (tuple, list)):
        raise ValueError("checkpoint Python RNG state is malformed")
    if not isinstance(cpu_state, torch.Tensor) or cpu_state.dtype != torch.uint8 or cpu_state.ndim != 1:
        raise ValueError("checkpoint CPU RNG state is malformed")
    if not isinstance(cuda_states, list) or any(
        not isinstance(item, torch.Tensor) or item.dtype != torch.uint8 or item.ndim != 1
        for item in cuda_states
    ):
        raise ValueError("checkpoint CUDA RNG state is malformed")
    try:
        probe = random.Random()
        probe.setstate(tuple(python_state))
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint Python RNG state is invalid") from exc
    return {
        "schema": "adgi-runtime-rng-v1",
        "python_random_state": tuple(python_state),
        "torch_cpu_rng_state": cpu_state.detach().clone(),
        "torch_cuda_rng_states": [item.detach().clone() for item in cuda_states],
    }


def _restore_runtime_state(value: Mapping[str, Any]) -> None:
    state = _validate_runtime_state(value)
    if state["torch_cuda_rng_states"] and (
        not torch.cuda.is_available()
        or len(state["torch_cuda_rng_states"]) != torch.cuda.device_count()
    ):
        raise ValueError("checkpoint CUDA RNG state does not match available devices")
    random.setstate(state["python_random_state"])
    torch.set_rng_state(state["torch_cpu_rng_state"].cpu())
    if state["torch_cuda_rng_states"]:
        torch.cuda.set_rng_state_all(state["torch_cuda_rng_states"])



@dataclass(frozen=True)
class NativeTrainingConfig:
    epochs: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    max_steps: Optional[int] = None
    seed: int = 17
    cognitive_state_mode: str = "pooled"
    activation_checkpointing: bool = False
    diagnostic_interval_steps: int = 100
    max_diagnostic_records: int = 1000

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm <= 0:
            raise ValueError("grad_clip_norm must be finite and positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("max_steps must be positive when supplied")
        if self.cognitive_state_mode not in ("pooled", "cross_attention"):
            raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
        if not isinstance(self.activation_checkpointing, bool):
            raise ValueError("activation_checkpointing must be a boolean")
        if (isinstance(self.diagnostic_interval_steps, bool)
                or not isinstance(self.diagnostic_interval_steps, int)
                or self.diagnostic_interval_steps <= 0):
            raise ValueError("diagnostic_interval_steps must be a positive integer")
        if (isinstance(self.max_diagnostic_records, bool)
                or not isinstance(self.max_diagnostic_records, int)
                or self.max_diagnostic_records <= 0):
            raise ValueError("max_diagnostic_records must be a positive integer")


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
        digest.update(bytes(tensor.view(torch.uint8).untyped_storage()))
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


def _validated_data_source_state(value: Any) -> Optional[dict[str, Any]]:
    """Validate a weights-only-safe, epoch-boundary data-source snapshot."""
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
    data_stateful.load_state_dict(copy.deepcopy(dict(saved_state)))


def _validated_multi_round_metadata(value: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalize MRKE v1 identity; legacy training remains explicitly round-unaware."""
    if value is None:
        return {"round_aware": False}
    if not isinstance(value, Mapping):
        raise TypeError("multi_round_metadata must be a mapping")
    clean = dict(value)
    if clean.get("schema") != "adgi-mrke-round-v1":
        raise ValueError("multi-round metadata schema is unsupported")
    required = {
        "schema", "round_id", "round_index", "round_objective",
        "source_corpus_id", "source_digest", "round_policy_version",
    }
    missing = required - set(clean)
    if missing:
        raise ValueError(f"multi-round metadata is missing fields: {sorted(missing)}")
    for key in ("round_id", "round_objective", "source_corpus_id", "round_policy_version"):
        if not isinstance(clean.get(key), str) or not clean[key].strip():
            raise ValueError(f"multi-round metadata {key} must be a non-empty string")
    index = clean.get("round_index")
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise ValueError("multi-round metadata round_index must be a positive integer")
    for key in ("source_digest", "prior_ledger_digest", "output_ledger_digest", "parent_checkpoint_sha256"):
        digest = clean.get(key)
        if digest is not None and (
            not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"multi-round metadata {key} must be a lowercase SHA-256 digest")
    if index > 1 and (
        not isinstance(clean.get("parent_round_id"), str) or not clean["parent_round_id"].strip()
        or not isinstance(clean.get("prior_extractions_ref"), str) or not clean["prior_extractions_ref"].strip()
        or not isinstance(clean.get("prior_ledger_digest"), str)
        or not isinstance(clean.get("parent_checkpoint_sha256"), str)
    ):
        raise ValueError(
            "later multi-round runs require parent_round_id, prior_extractions_ref, prior_ledger_digest and parent_checkpoint_sha256"
        )
    clean["round_aware"] = True
    _safe_metadata(clean, "multi_round_metadata")
    return clean


def save_native_checkpoint(
    path: str | os.PathLike[str],
    model: Any,
    *,
    optimizer: Any = None,
    training_state: Optional[Mapping[str, Any]] = None,
    tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    base_fingerprint_manifest: Optional[Mapping[str, Any]] = None,
    continual_learning_state: Optional[Mapping[str, Any]] = None,
    replay_buffer_state: Optional[Mapping[str, Any]] = None,
    data_source_state: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save model/optimizer state and safe, versioned metadata."""
    _require_torch()
    state = dict(training_state or {})
    tokenizer = dict(tokenizer_metadata or {})
    base_manifest = None
    if base_fingerprint_manifest is not None:
        if not isinstance(base_fingerprint_manifest, Mapping):
            raise TypeError("base_fingerprint_manifest must be a mapping")
        from .native_fingerprints import validate_base_fingerprint_manifest
        base_manifest = dict(base_fingerprint_manifest)
        validate_base_fingerprint_manifest(
            base_manifest, model.config, model=model, tokenizer_metadata=tokenizer,
        )
        _safe_metadata(base_manifest, "base_fingerprint_manifest")
    continual_state = _validated_ewc_checkpoint_state(continual_learning_state)
    replay_state = _validated_replay_buffer_state(replay_buffer_state)
    data_state = _validated_data_source_state(data_source_state)
    first_parameter = next(iter(model.parameters()), None)
    execution_profile = build_execution_profile(
        first_parameter.device if first_parameter is not None else "cpu"
    )
    runtime_state = _capture_runtime_state()
    _safe_metadata(state, "training_state")
    _safe_metadata(tokenizer, "tokenizer_metadata")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "training_state": state,
        "tokenizer_metadata": tokenizer,
        "base_fingerprint_manifest": base_manifest,
        "continual_learning_state": continual_state,
        "replay_buffer_state": replay_state,
        "data_source_state": data_state,
        "runtime_state": runtime_state,
        "execution_profile": execution_profile,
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
    expected_sampler_config: Optional[Mapping[str, Any]] = None,
    replay_buffer: Any = None,
    require_replay_state: bool = False,
    expected_multi_round_metadata: Optional[Mapping[str, Any]] = None,
    allow_multi_round_transition: bool = False,
    expected_base_fingerprint_manifest: Optional[Mapping[str, Any]] = None,
    require_rng_state: bool = False,
    require_matching_execution_profile: bool = False,
    expected_tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    sampler_state_validator: Any = None,
    require_data_source_state: bool = False,
    expected_data_source_identity: Optional[Mapping[str, Any]] = None,
    data_source_validator: Any = None,
    require_data_source_preflight: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint using PyTorch's restricted weights-only unpickler."""
    _require_torch()
    if not isinstance(allow_multi_round_transition, bool):
        raise TypeError("allow_multi_round_transition must be a boolean")
    with open(path, "rb") as checkpoint_handle:
        before = os.fstat(checkpoint_handle.fileno())
        checkpoint_digest = hashlib.sha256()
        while True:
            chunk = checkpoint_handle.read(1024 * 1024)
            if not chunk:
                break
            checkpoint_digest.update(chunk)
        after_digest = os.fstat(checkpoint_handle.fileno())
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after_digest, field) for field in stable_fields):
            raise ValueError("checkpoint changed while computing its parent identity digest")
        checkpoint_file_sha256 = checkpoint_digest.hexdigest()
        checkpoint_handle.seek(0)
        payload = torch.load(checkpoint_handle, map_location=map_location, weights_only=True)
        after_load = os.fstat(checkpoint_handle.fileno())
        if any(getattr(before, field) != getattr(after_load, field) for field in stable_fields):
            raise ValueError("checkpoint changed while loading its parent identity")
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI checkpoint schema")
    if not isinstance(require_rng_state, bool) or not isinstance(require_matching_execution_profile, bool):
        raise TypeError("checkpoint RNG/profile strictness flags must be booleans")
    saved_runtime_state = payload.get("runtime_state")
    if saved_runtime_state is not None:
        saved_runtime_state = _validate_runtime_state(saved_runtime_state)
    elif require_rng_state:
        raise ValueError("checkpoint is missing runtime RNG state")
    first_parameter = next(iter(model.parameters()), None)
    current_execution_profile = build_execution_profile(
        first_parameter.device if first_parameter is not None else "cpu"
    )
    execution_profile_compatibility = compare_execution_profiles(
        payload.get("execution_profile"), current_execution_profile
    )
    if require_matching_execution_profile and execution_profile_compatibility["status"] != "match":
        raise ValueError("checkpoint execution profile does not match current runtime")
    if not isinstance(require_data_source_state, bool) or not isinstance(require_data_source_preflight, bool):
        raise TypeError("data-source strictness flags must be booleans")
    if require_data_source_preflight and not require_data_source_state:
        raise ValueError("require_data_source_preflight requires require_data_source_state=True")
    if data_source_validator is not None and not callable(data_source_validator):
        raise TypeError("data_source_validator must be callable")
    if require_data_source_preflight and data_source_validator is None:
        raise ValueError("strict data-source preflight requires validate_state_dict(state)")
    data_source_state = _validated_data_source_state(payload.get("data_source_state"))
    if require_data_source_state and data_source_state is None:
        raise ValueError("checkpoint is missing data source state")
    if expected_data_source_identity is not None:
        if data_source_state is None or not isinstance(expected_data_source_identity, Mapping):
            raise ValueError("checkpoint data source identity is missing or invalid")
        for key in ("schema", "source_fingerprint", "sampler_fingerprint"):
            if expected_data_source_identity.get(key) != data_source_state.get(key):
                raise ValueError(f"checkpoint data source {key} does not match requested source")
    data_source_preflight_performed = False
    if data_source_state is not None and data_source_validator is not None:
        data_source_validator(copy.deepcopy(data_source_state))
        data_source_preflight_performed = True
    # Corpus/tokenizer identity is a pre-mutation gate.
    if expected_tokenizer_metadata is not None:
        if not isinstance(expected_tokenizer_metadata, Mapping):
            raise TypeError("expected_tokenizer_metadata must be a mapping")
        saved_tokenizer_metadata = payload.get("tokenizer_metadata", {})
        if not isinstance(saved_tokenizer_metadata, Mapping):
            raise ValueError("checkpoint tokenizer metadata must be a mapping")
        if dict(saved_tokenizer_metadata) != dict(expected_tokenizer_metadata):
            raise ValueError("checkpoint tokenizer/data metadata does not match the requested training corpus")
    expected_config = model.config.to_dict()
    saved_config = payload.get("model_config")
    model_state = payload.get("model_state")
    if not isinstance(saved_config, dict):
        raise ValueError("checkpoint model_config must be a mapping")
    if not isinstance(model_state, dict):
        raise ValueError("checkpoint model_state must be a mapping")
    saved_base_manifest = payload.get("base_fingerprint_manifest")
    if expected_base_fingerprint_manifest is not None and not isinstance(saved_base_manifest, Mapping):
        raise ValueError("checkpoint is missing the frozen base fingerprint manifest")
    if saved_base_manifest is not None:
        if not isinstance(saved_base_manifest, Mapping):
            raise ValueError("checkpoint base fingerprint manifest must be a mapping")
        from .native_fingerprints import validate_base_fingerprint_manifest
        checkpoint_tokenizer_metadata = payload.get("tokenizer_metadata", {})
        if not isinstance(checkpoint_tokenizer_metadata, Mapping):
            raise ValueError("checkpoint tokenizer metadata must be a mapping")
        validate_base_fingerprint_manifest(
            saved_base_manifest, model.config, model=model,
            tokenizer_metadata=checkpoint_tokenizer_metadata,
        )
    if expected_base_fingerprint_manifest is not None:
        if not isinstance(expected_base_fingerprint_manifest, Mapping):
            raise TypeError("expected_base_fingerprint_manifest must be a mapping")
        from .native_fingerprints import validate_base_fingerprint_manifest
        try:
            validate_base_fingerprint_manifest(
                expected_base_fingerprint_manifest, model.config, model=model,
                tokenizer_metadata=payload.get("tokenizer_metadata", {}),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "checkpoint frozen base fingerprint does not match the requested identity"
            ) from exc
        if dict(saved_base_manifest) != dict(expected_base_fingerprint_manifest):
            raise ValueError("checkpoint frozen base fingerprint does not match the requested identity")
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
        if key not in ("max_position_embeddings", "activation_checkpointing")
    }
    expected_architecture = {
        key: value for key, value in expected_config.items()
        if key not in ("max_position_embeddings", "activation_checkpointing")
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
    saved_multi_round = training_metadata.get("multi_round", {"round_aware": False})
    if not isinstance(saved_multi_round, Mapping):
        raise ValueError("checkpoint multi_round metadata must be a mapping")
    expected_multi_round = _validated_multi_round_metadata(expected_multi_round_metadata)
    if saved_multi_round.get("round_aware") is True or "schema" in saved_multi_round:
        normalized_saved_multi_round = _validated_multi_round_metadata(saved_multi_round)
    elif set(saved_multi_round).issubset({"round_aware"}) and saved_multi_round.get("round_aware", False) is False:
        normalized_saved_multi_round = {"round_aware": False}
    else:
        raise ValueError("checkpoint multi_round metadata is malformed or missing its MRKE schema")
    if normalized_saved_multi_round != expected_multi_round:
        if not allow_multi_round_transition:
            raise ValueError("checkpoint multi-round identity does not match the requested run")
        if not normalized_saved_multi_round.get("round_aware") or not expected_multi_round.get("round_aware"):
            raise ValueError("cross-round transition requires round-aware parent and child metadata")
        parent_index = normalized_saved_multi_round["round_index"]
        child_index = expected_multi_round["round_index"]
        if child_index != parent_index + 1:
            raise ValueError("cross-round transition must advance exactly one round")
        if expected_multi_round["round_id"] == normalized_saved_multi_round["round_id"]:
            raise ValueError("child round_id must differ from the parent round_id")
        if expected_multi_round.get("parent_round_id") != normalized_saved_multi_round["round_id"]:
            raise ValueError("child parent_round_id does not match checkpoint round_id")
        if expected_multi_round.get("parent_checkpoint_sha256") != checkpoint_file_sha256:
            raise ValueError("parent checkpoint SHA-256 does not match the supplied checkpoint")
        expected_ledger = expected_multi_round.get("prior_ledger_digest")
        parent_output_ledger = normalized_saved_multi_round.get("output_ledger_digest")
        if not expected_ledger or not parent_output_ledger or expected_ledger != parent_output_ledger:
            raise ValueError("child prior_ledger_digest does not match parent output ledger digest")
    if sampler_state_validator is not None and not callable(sampler_state_validator):
        raise TypeError("sampler_state_validator must be callable")
    if expected_sampler_config is not None:
        if not isinstance(expected_sampler_config, Mapping):
            raise TypeError("expected_sampler_config must be a mapping")
        saved_sampler = training_metadata.get("sampler")
        if not isinstance(saved_sampler, Mapping):
            raise ValueError("checkpoint is missing deterministic data sampler state")
        for key, expected_value in expected_sampler_config.items():
            if saved_sampler.get(key) != expected_value:
                raise ValueError(f"checkpoint sampler {key} does not match requested data loader")
        completed_epochs = training_metadata.get("completed_epochs")
        saved_epoch = saved_sampler.get("epoch")
        if (isinstance(completed_epochs, bool) or not isinstance(completed_epochs, int)
                or completed_epochs <= 0 or saved_epoch != completed_epochs - 1):
            raise ValueError("checkpoint sampler epoch does not match completed training epochs")
    saved_sampler_state = training_metadata.get("sampler")
    if sampler_state_validator is not None:
        if not isinstance(saved_sampler_state, Mapping):
            raise ValueError("checkpoint is missing deterministic data sampler state")
        # Validate against a detached sampler/provider before model, optimizer,
        # replay or RNG state can be mutated.
        sampler_state_validator(copy.deepcopy(dict(saved_sampler_state)))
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
            if parameter.requires_grad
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
        optimizer_probe = copy.deepcopy(optimizer)
        optimizer_probe.load_state_dict(optimizer_state)

    model.load_state_dict(model_state, strict=True)
    optimizer_state_restored = False
    if optimizer is not None and not legacy_lcsi_checkpoint:
        optimizer.load_state_dict(optimizer_state)
        optimizer_state_restored = True
    if replay_state is not None and replay_buffer is not None:
        replay_buffer.load_state_dict(replay_state)
    # Adding LCSI changes optimizer parameter-group positions. A pre-LCSI
    # optimizer state cannot be mapped safely; keep the caller's fresh optimizer.
    result = {
        "training_state": payload.get("training_state", {}),
        "tokenizer_metadata": payload.get("tokenizer_metadata", {}),
        "base_fingerprint_manifest": saved_base_manifest,
        "schema": payload["schema"],
        "optimizer_state_restored": optimizer_state_restored,
        "legacy_lcsi_checkpoint": legacy_lcsi_checkpoint,
        "continual_learning_state": continual_state,
        "replay_buffer_state": replay_state,
        "data_source_state": data_source_state,
        "data_source_preflight_performed": data_source_preflight_performed,
        "runtime_state": saved_runtime_state,
        "rng_state_restored": False,
        "execution_profile_compatibility": execution_profile_compatibility,
    }
    if saved_runtime_state is not None:
        previous_runtime_state = _capture_runtime_state()
        try:
            _restore_runtime_state(saved_runtime_state)
        except Exception:
            _restore_runtime_state(previous_runtime_state)
            raise
        result["rng_state_restored"] = True
    return result


def _prepare_batch(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    if not isinstance(batch, Mapping) or "input_ids" not in batch:
        raise TypeError("each training batch must be a mapping containing input_ids")
    prepared = {}
    allowed = {
        "input_ids", "attention_mask", "labels", "segment_ids", "position_ids",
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

def _effective_shifted_labels(prepared: Mapping[str, Any]) -> Any:
    """Return the exact next-token labels scored by ADGINativeTransformer.forward()."""
    labels = prepared["labels"]
    attention_mask = prepared.get("attention_mask")
    context_ids = prepared.get("context_input_ids")
    if context_ids is not None:
        context_labels = torch.full(
            context_ids.shape, -100, device=labels.device, dtype=labels.dtype,
        )
        labels = torch.cat((context_labels, labels), dim=1)
        context_mask = prepared.get("context_attention_mask")
        if context_mask is None:
            context_mask = torch.ones(
                context_ids.shape, device=labels.device,
                dtype=(attention_mask.dtype if attention_mask is not None else torch.long),
            )
        if attention_mask is not None:
            attention_mask = torch.cat(
                (context_mask.to(attention_mask.dtype), attention_mask), dim=1,
            )
        elif prepared.get("context_attention_mask") is not None:
            attention_mask = torch.cat((
                context_mask.to(torch.long),
                torch.ones(
                    prepared["input_ids"].shape,
                    device=labels.device, dtype=torch.long,
                ),
            ), dim=1)
    if attention_mask is not None:
        if attention_mask.shape != labels.shape:
            raise ValueError("effective attention mask must match labels when counting targets")
        labels = labels.masked_fill(~attention_mask.bool(), -100)
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError("labels must contain at least two sequence positions")
    return labels[:, 1:]


def _count_valid_next_token_targets(prepared: Mapping[str, Any]) -> int:
    """Count exactly the labels scored by ADGINativeTransformer.forward()."""
    return int((_effective_shifted_labels(prepared) != -100).sum().item())


def _prediction_diagnostic_counts(
    logits: Any,
    shifted_labels: Any,
    *,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Compute bounded-memory prediction diagnostics over valid next-token targets."""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise ValueError("evaluation logits must have shape [batch, sequence, vocabulary]")
    if (
        not isinstance(shifted_labels, torch.Tensor)
        or shifted_labels.ndim != 2
        or logits.shape[:2] != (shifted_labels.shape[0], shifted_labels.shape[1] + 1)
    ):
        raise ValueError("evaluation logits and shifted labels have incompatible shapes")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("prediction diagnostic chunk_size must be a positive integer")

    valid_mask = shifted_labels.ne(-100)
    target_tokens = int(valid_mask.sum().item())
    if target_tokens <= 0:
        raise ValueError("prediction diagnostics require at least one valid target token")

    vocabulary_size = int(logits.shape[-1])
    top_k = min(5, vocabulary_size)
    predicted_token_counts = torch.zeros(
        vocabulary_size, dtype=torch.long, device=logits.device,
    )
    top1_correct = 0
    top5_correct = 0
    entropy_sum = 0.0
    first_correct = 0
    first_count = 0
    position_names = ("early", "middle", "late")
    position_correct = {name: 0 for name in position_names}
    position_counts = {name: 0 for name in position_names}
    processed_target_tokens = 0

    # Iterate one sequence row at a time: flattening logits[:, :-1, :] across
    # batch rows can materialize a full-size copy because each row has a gap
    # where its final (non-prediction) position was sliced away.
    for row_index in range(logits.shape[0]):
        row_positions = valid_mask[row_index].nonzero(as_tuple=False).flatten()
        row_count = int(row_positions.numel())
        if row_count == 0:
            continue
        row_logits = logits[row_index, :-1, :]
        row_targets = shifted_labels[row_index].index_select(0, row_positions)
        row_correct_chunks = []

        for offset in range(0, row_count, chunk_size):
            selected = row_positions[offset:offset + chunk_size]
            chunk_logits = row_logits.index_select(0, selected).float()
            if not torch.isfinite(chunk_logits).all().item():
                raise FloatingPointError("evaluation logits contain non-finite values")
            log_probs = torch.log_softmax(chunk_logits, dim=-1)
            probabilities = log_probs.exp()
            entropy_sum += float(
                (-(probabilities * log_probs).sum(dim=-1)).sum().item()
            )
            top_ids = torch.topk(log_probs, k=top_k, dim=-1).indices
            targets = row_targets[offset:offset + selected.numel()]
            correct = top_ids[:, 0].eq(targets)
            top1_correct += int(correct.sum().item())
            top5_correct += int(
                top_ids.eq(targets.unsqueeze(-1)).any(dim=-1).sum().item()
            )
            row_correct_chunks.append(correct)
            predicted_token_counts += torch.bincount(
                top_ids[:, 0], minlength=vocabulary_size,
            )

        row_correct = torch.cat(row_correct_chunks)
        if row_correct.numel() != row_count:
            raise RuntimeError("prediction diagnostic row count does not match valid targets")
        first_correct += int(row_correct[0].item())
        first_count += 1
        for name, segment in zip(position_names, torch.tensor_split(row_correct, 3)):
            if segment.numel():
                position_correct[name] += int(segment.sum().item())
                position_counts[name] += int(segment.numel())
        processed_target_tokens += row_count

    if processed_target_tokens != target_tokens:
        raise RuntimeError("prediction diagnostic row accounting does not match target count")
    return {
        "target_tokens": target_tokens,
        "top1_correct": top1_correct,
        "top5_correct": top5_correct,
        "entropy_sum_nats": entropy_sum,
        "predicted_token_counts": predicted_token_counts,
        "first_target_correct": first_correct,
        "first_target_count": first_count,
        "position_correct": position_correct,
        "position_counts": position_counts,
    }

def evaluate_native_transformer(
    model: Any,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: Any = None,
    cognitive_state_mode: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate token-weighted loss and bounded-memory next-token diagnostics."""
    _require_torch()
    if device is None:
        device = next(model.parameters()).device
    if cognitive_state_mode is not None and cognitive_state_mode not in ("pooled", "cross_attention"):
        raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
    was_training = model.training
    model.eval()
    total_lm_loss = 0.0
    total_target_tokens = 0
    total_moe_aux_loss = 0.0
    batch_count = 0
    top1_correct = 0
    top5_correct = 0
    entropy_sum_nats = 0.0
    first_target_correct = 0
    first_target_count = 0
    position_correct = {"early": 0, "middle": 0, "late": 0}
    position_counts = {"early": 0, "middle": 0, "late": 0}
    predicted_token_counts = None
    try:
        with torch.no_grad():
            for batch in batches:
                prepared = _prepare_batch(batch, device)
                has_state = any(key in prepared for key in (
                    "cognitive_state_vectors", "cognitive_state_input_ids",
                ))
                if has_state and cognitive_state_mode is not None:
                    batch_mode = prepared.get("cognitive_state_mode", cognitive_state_mode)
                    if batch_mode != cognitive_state_mode:
                        raise ValueError("evaluation batch LCSI mode does not match requested mode")
                    prepared["cognitive_state_mode"] = cognitive_state_mode
                target_count = _count_valid_next_token_targets(prepared)
                if target_count <= 0:
                    raise ValueError("evaluation batch must contain at least one valid next-token target")
                output = model(**prepared)
                lm_loss = output.get("language_model_loss")
                if lm_loss is None or not torch.isfinite(lm_loss).item():
                    raise FloatingPointError("evaluation produced a missing or non-finite language-model loss")
                moe_loss = output.get("moe_aux_loss")
                if moe_loss is not None:
                    if not torch.isfinite(moe_loss).item():
                        raise FloatingPointError("evaluation produced a non-finite MoE auxiliary loss")
                    total_moe_aux_loss += float(moe_loss.item())
                logits = output.get("logits")
                if logits is None:
                    raise ValueError("evaluation model output is missing logits")
                prediction_counts = _prediction_diagnostic_counts(
                    logits, _effective_shifted_labels(prepared),
                )
                if prediction_counts["target_tokens"] != target_count:
                    raise RuntimeError("prediction diagnostics do not match the language-model target count")
                if predicted_token_counts is None:
                    predicted_token_counts = prediction_counts["predicted_token_counts"].clone()
                elif predicted_token_counts.numel() != prediction_counts["predicted_token_counts"].numel():
                    raise ValueError("evaluation vocabulary size changed between batches")
                else:
                    predicted_token_counts += prediction_counts["predicted_token_counts"]
                total_lm_loss += float(lm_loss.item()) * target_count
                total_target_tokens += target_count
                top1_correct += prediction_counts["top1_correct"]
                top5_correct += prediction_counts["top5_correct"]
                entropy_sum_nats += prediction_counts["entropy_sum_nats"]
                first_target_correct += prediction_counts["first_target_correct"]
                first_target_count += prediction_counts["first_target_count"]
                for name in position_correct:
                    position_correct[name] += prediction_counts["position_correct"][name]
                    position_counts[name] += prediction_counts["position_counts"][name]
                batch_count += 1
    finally:
        model.train(was_training)
    if batch_count == 0 or total_target_tokens == 0 or predicted_token_counts is None:
        raise ValueError("evaluation batches must not be empty")
    lm_mean = total_lm_loss / total_target_tokens
    moe_mean = total_moe_aux_loss / batch_count
    top_counts, top_ids = torch.topk(
        predicted_token_counts, k=min(5, predicted_token_counts.numel()),
    )
    top_predicted_tokens = [
        {
            "token_id": int(token_id),
            "count": int(count),
            "share": float(count) / total_target_tokens,
        }
        for token_id, count in zip(top_ids.tolist(), top_counts.tolist())
    ]
    return {
        "loss": lm_mean + moe_mean,
        "language_model_loss": lm_mean,
        "moe_aux_loss": moe_mean,
        "target_tokens": total_target_tokens,
        "batch_count": batch_count,
        "top1_accuracy": top1_correct / total_target_tokens,
        "top5_accuracy": top5_correct / total_target_tokens,
        "mean_prediction_entropy_nats": entropy_sum_nats / total_target_tokens,
        "top_predicted_token_id": top_predicted_tokens[0]["token_id"],
        "top_predicted_token_count": top_predicted_tokens[0]["count"],
        "top_predicted_token_share": top_predicted_tokens[0]["share"],
        "top_predicted_tokens": top_predicted_tokens,
        "first_target_token_top1_accuracy": (
            first_target_correct / first_target_count if first_target_count else None
        ),
        "first_target_token_count": first_target_count,
        "early_target_top1_accuracy": (
            position_correct["early"] / position_counts["early"]
            if position_counts["early"] else None
        ),
        "early_target_tokens": position_counts["early"],
        "middle_target_top1_accuracy": (
            position_correct["middle"] / position_counts["middle"]
            if position_counts["middle"] else None
        ),
        "middle_target_tokens": position_counts["middle"],
        "late_target_top1_accuracy": (
            position_correct["late"] / position_counts["late"]
            if position_counts["late"] else None
        ),
        "late_target_tokens": position_counts["late"],
    }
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
    checkpoint_callback: Optional[Any] = None,
    resume_from: Optional[str | os.PathLike[str]] = None,
    tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    base_fingerprint_manifest: Optional[Mapping[str, Any]] = None,
    device: Any = None,
    ewc_state: Optional[Mapping[str, Any]] = None,
    ewc_strength: float = 0.0,
    replay_buffer: Any = None,
    replay_count: int = 0,
    replay_seed: int = 0,
    multi_round_metadata: Optional[Mapping[str, Any]] = None,
    allow_multi_round_transition: bool = False,
    data_stateful: Any = None,
    require_data_source_state: bool = False,
    require_data_source_preflight: bool = False,
    require_rng_state: bool = False,
) -> dict[str, Any]:
    """Train with AdamW, accumulation, clipping, validation and resumable checkpoints.

    Batches must be re-iterable when epochs > 1. Checkpoints are written at epoch
    boundaries, so resume starts at the next complete epoch.
    """
    _require_torch()
    config.validate()
    if checkpoint_callback is not None and not callable(checkpoint_callback):
        raise TypeError("checkpoint_callback must be callable")
    if bool(getattr(model.config, "activation_checkpointing", False)) != config.activation_checkpointing:
        raise ValueError("model activation_checkpointing must match NativeTrainingConfig")
    validated_multi_round = _validated_multi_round_metadata(multi_round_metadata)
    if not isinstance(require_data_source_state, bool) or not isinstance(require_data_source_preflight, bool):
        raise TypeError("data-source strictness flags must be booleans")
    if not isinstance(require_rng_state, bool):
        raise TypeError("require_rng_state must be a boolean")
    if require_rng_state and resume_from is None:
        raise ValueError("require_rng_state requires resume_from")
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
        raise ValueError("require_data_source_preflight requires data_stateful.validate_state_dict(state)")
    if not isinstance(allow_multi_round_transition, bool):
        raise TypeError("allow_multi_round_transition must be a boolean")
    if validated_multi_round.get("round_index", 1) > 1 and resume_from is None:
        raise ValueError("later MRKE rounds require resuming from the declared parent checkpoint")
    if allow_multi_round_transition and resume_from is None:
        raise ValueError("multi-round transition authorization requires a parent checkpoint")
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
    sampler = getattr(train_batches, "sampler", None)
    sampler_state_dict = getattr(sampler, "state_dict", None)
    sampler_load_state_dict = getattr(sampler, "load_state_dict", None)
    sampler_set_epoch = getattr(sampler, "set_epoch", None)
    if resume_from is not None:
        expected_sampler_config = None
        if callable(sampler_state_dict):
            current_sampler_state = sampler_state_dict()
            expected_sampler_config = {
                "schema": current_sampler_state.get("schema"),
                "seed": current_sampler_state.get("seed"),
            }
        sampler_state_validator = None
        if callable(sampler_load_state_dict):
            def sampler_state_validator(state):
                explicit_validator = getattr(sampler, "validate_state_dict", None)
                if callable(explicit_validator):
                    explicit_validator(copy.deepcopy(state))
                    return
                candidate_sampler = copy.deepcopy(sampler)
                candidate_loader = getattr(candidate_sampler, "load_state_dict", None)
                if not callable(candidate_loader):
                    raise TypeError("copied sampler does not implement load_state_dict(state)")
                candidate_loader(copy.deepcopy(state))
        current_data_source_state = _read_data_source_state(data_stateful)
        expected_data_source_identity = (
            {key: current_data_source_state[key] for key in (
                "schema", "source_fingerprint", "sampler_fingerprint",
            )}
            if current_data_source_state is not None else None
        )
        restored = load_native_checkpoint(
            resume_from, model, optimizer=optimizer, map_location=device,
            expected_sampler_config=expected_sampler_config,
            expected_ewc_state=ewc_state if ewc_strength > 0 else None,
            require_ewc_state=ewc_strength > 0,
            expected_ewc_strength=ewc_strength,
            expected_cognitive_state_mode=config.cognitive_state_mode,
            allow_legacy_pooled_mode=(config.cognitive_state_mode == "pooled"),
            expected_replay_config={"samples_per_epoch": replay_count, "seed": replay_seed},
            replay_buffer=replay_buffer,
            require_replay_state=replay_count > 0,
            expected_multi_round_metadata=multi_round_metadata,
            allow_multi_round_transition=allow_multi_round_transition,
            expected_base_fingerprint_manifest=base_fingerprint_manifest,
            expected_tokenizer_metadata=tokenizer_metadata,
            sampler_state_validator=sampler_state_validator,
            require_rng_state=require_rng_state,
            require_data_source_state=require_data_source_state,
            expected_data_source_identity=expected_data_source_identity,
            data_source_validator=data_source_validator,
            require_data_source_preflight=require_data_source_preflight,
        )
        data_state = restored["data_source_state"]
        data_source_state_restored = False
        if data_state is not None and data_stateful is not None:
            restored_rng_snapshot = _capture_runtime_state() if restored["rng_state_restored"] else None
            _restore_data_source_state(data_stateful, data_state)
            if restored_rng_snapshot is not None:
                _restore_runtime_state(restored_rng_snapshot)
            data_source_state_restored = True
        elif require_data_source_state:
            raise ValueError("a stateful data source is required to restore checkpoint data state")
        data_source_preflight_performed = restored["data_source_preflight_performed"]
        prior_state = restored["training_state"]
        saved_sampler_state = prior_state.get("sampler")
        if callable(sampler_load_state_dict):
            if not isinstance(saved_sampler_state, Mapping):
                raise ValueError("checkpoint is missing deterministic data sampler state; exact resume is not possible")
            sampler_load_state_dict(dict(saved_sampler_state))
        elif saved_sampler_state is not None:
            raise ValueError("checkpoint requires a deterministic sampler but the current loader does not provide one")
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
            if saved_config.get("activation_checkpointing", False) != config.activation_checkpointing:
                raise ValueError("checkpoint activation_checkpointing does not match requested training execution policy")
        start_epoch = int(prior_state.get("completed_epochs", 0))
        global_step = int(prior_state.get("global_step", 0))
        history = list(prior_state.get("history", []))
        diagnostic_history = list(prior_state.get("diagnostic_history", []))
    else:
        torch.manual_seed(config.seed)
        data_source_state_restored = False
        data_source_preflight_performed = False
        start_epoch = 0
        global_step = 0
        history = []
        diagnostic_history = []
    if len(diagnostic_history) > config.max_diagnostic_records:
        diagnostic_history = diagnostic_history[-config.max_diagnostic_records:]
    if config.epochs + start_epoch <= start_epoch:
        raise ValueError("no training epochs requested")
    if train_batch_factory is None and config.epochs > 1 and iter(train_batches) is train_batches:
        raise TypeError("train_batches must be re-iterable when epochs > 1")

    model.train()
    stop = False
    for epoch_index in range(start_epoch, start_epoch + config.epochs):
        if config.max_steps is not None and global_step >= config.max_steps:
            stop = True
            break
        if callable(sampler_set_epoch):
            sampler_set_epoch(epoch_index)
        optimizer.zero_grad(set_to_none=True)
        epoch_language_model_loss_numerator = 0.0
        epoch_target_tokens = 0
        epoch_moe_aux_loss_sum = 0.0
        epoch_ewc_penalty_sum = 0.0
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
        optimizer_update_count = 0
        epoch_train_batches = (
            train_batch_factory(data_stateful)
            if train_batch_factory is not None else train_batches
        )
        if epoch_train_batches is None or not hasattr(epoch_train_batches, "__iter__"):
            raise TypeError("train_batch_factory must return an iterable for each epoch")
        batch_stream = iter(chain(
            ((False, item) for item in epoch_train_batches),
            ((True, item) for item in replay_batches),
        ))
        while True:
            raw_group = list(islice(batch_stream, config.gradient_accumulation_steps))
            if not raw_group:
                break
            prepared_group = []
            target_counts = []
            for is_replay_batch, batch in raw_group:
                prepared = _prepare_batch(batch, device)
                has_state = any(key in prepared for key in (
                    "cognitive_state_vectors", "cognitive_state_input_ids",
                ))
                if has_state:
                    batch_mode = prepared.get("cognitive_state_mode", config.cognitive_state_mode)
                    if batch_mode != config.cognitive_state_mode:
                        raise ValueError("training batch LCSI mode does not match NativeTrainingConfig")
                    prepared["cognitive_state_mode"] = config.cognitive_state_mode
                target_count = _count_valid_next_token_targets(prepared)
                if target_count <= 0:
                    raise ValueError("training batch must contain at least one valid next-token target")
                prepared_group.append((is_replay_batch, prepared))
                target_counts.append(target_count)
            group_target_tokens = sum(target_counts)
            if group_target_tokens <= 0:
                raise RuntimeError("gradient accumulation group has no valid next-token targets")

            update_lm_loss_numerator = 0.0
            for (is_replay_batch, prepared), target_count in zip(prepared_group, target_counts):
                output = model(**prepared)
                language_model_loss = output.get("language_model_loss")
                if language_model_loss is None or not torch.isfinite(language_model_loss).item():
                    raise FloatingPointError("training produced a missing or non-finite language-model loss")
                moe_aux_loss = output.get("moe_aux_loss")
                objective = language_model_loss * (target_count / group_target_tokens)
                if moe_aux_loss is not None:
                    if not torch.isfinite(moe_aux_loss).item():
                        raise FloatingPointError("training produced a non-finite MoE auxiliary loss")
                    # Router balance is a batch-level objective, not a per-target
                    # token loss. Average it over microbatches in this update.
                    objective = objective + moe_aux_loss / len(prepared_group)
                    epoch_moe_aux_loss_sum += float(moe_aux_loss.detach().item())
                if not torch.isfinite(objective).item():
                    raise FloatingPointError("training produced a non-finite accumulation objective")
                objective.backward()
                batch_count += 1
                if is_replay_batch:
                    replay_batch_count += 1
                else:
                    current_batch_count += 1
                weighted_lm_loss = float(language_model_loss.detach().item()) * target_count
                epoch_language_model_loss_numerator += weighted_lm_loss
                update_lm_loss_numerator += weighted_lm_loss
                epoch_target_tokens += target_count

            penalty = torch.zeros((), device=device, dtype=torch.float32)
            if ewc_strength > 0:
                from .native_continual_learning import ewc_penalty
                penalty = ewc_penalty(model, ewc_state, strength=ewc_strength)
                if not torch.isfinite(penalty).item():
                    raise FloatingPointError("training produced a non-finite EWC penalty")
                # EWC is defined once per optimizer update, not once per microbatch.
                penalty.backward()
            epoch_ewc_penalty_sum += float(penalty.detach().item())
            pre_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip_norm
            )
            if not torch.isfinite(pre_clip_grad_norm).item():
                raise FloatingPointError("training produced a non-finite pre-clipping gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            optimizer_update_count += 1
            hit_max_steps = config.max_steps is not None and global_step >= config.max_steps
            if (global_step % config.diagnostic_interval_steps == 0) or hit_max_steps:
                diagnostic_record = {
                    "epoch": epoch_index + 1,
                    "global_step": global_step,
                    "language_model_loss": update_lm_loss_numerator / group_target_tokens,
                    "pre_clip_grad_norm": float(pre_clip_grad_norm.detach().item()),
                    "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
                    "target_tokens": group_target_tokens,
                }
                if not all(math.isfinite(value) for value in (
                    diagnostic_record["language_model_loss"],
                    diagnostic_record["pre_clip_grad_norm"],
                    *diagnostic_record["learning_rates"],
                )):
                    raise FloatingPointError("training produced non-finite step diagnostics")
                diagnostic_history.append(diagnostic_record)
                diagnostic_history = diagnostic_history[-config.max_diagnostic_records:]
            if hit_max_steps:
                stop = True
                break
        if optimizer_update_count and (
            not diagnostic_history or diagnostic_history[-1].get("global_step") != global_step
        ):
            # Always retain the final update of a completed/partial epoch, even
            # when the configured sampling interval has not been reached.
            final_diagnostic = {
                "epoch": epoch_index + 1,
                "global_step": global_step,
                "language_model_loss": update_lm_loss_numerator / group_target_tokens,
                "pre_clip_grad_norm": float(pre_clip_grad_norm.detach().item()),
                "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
                "target_tokens": group_target_tokens,
            }
            if not all(math.isfinite(value) for value in (
                final_diagnostic["language_model_loss"],
                final_diagnostic["pre_clip_grad_norm"],
                *final_diagnostic["learning_rates"],
            )):
                raise FloatingPointError("training produced non-finite final step diagnostics")
            diagnostic_history.append(final_diagnostic)
            diagnostic_history = diagnostic_history[-config.max_diagnostic_records:]
        if batch_count == 0:
            raise ValueError("training batches must not be empty")
        # A max_steps stop can interrupt the epoch and replay stream. Do not
        # advance the epoch/replay cursor or write a checkpoint that would
        # falsely claim the partial epoch was completed.
        if stop:
            break
        language_model_mean = epoch_language_model_loss_numerator / epoch_target_tokens
        moe_aux_mean = epoch_moe_aux_loss_sum / batch_count
        ewc_penalty_mean = epoch_ewc_penalty_sum / optimizer_update_count
        record: dict[str, Any] = {
            "epoch": epoch_index + 1,
            "train_loss": language_model_mean + moe_aux_mean + ewc_penalty_mean,
            "language_model_loss": language_model_mean,
            "moe_aux_loss": moe_aux_mean,
            "ewc_penalty": ewc_penalty_mean,
            "target_tokens": epoch_target_tokens,
            "batch_count": batch_count,
            "optimizer_update_count": optimizer_update_count,
            "current_batch_count": current_batch_count,
            "replay_batch_count": replay_batch_count,
            "global_step": global_step,
        }
        if validation_batches is not None:
            record["validation"] = evaluate_native_transformer(
                model, validation_batches, device=device,
                cognitive_state_mode=config.cognitive_state_mode,
            )
            model.train()
        history.append(record)
        checkpoint_training_state = {
            "completed_epochs": epoch_index + 1,
            "multi_round": validated_multi_round,
            "global_step": global_step,
            "history": history,
            "diagnostic_history": diagnostic_history,
            "training_config": asdict(config),
            "continual_learning": {
                "method": "ewc-diagonal-fisher" if ewc_strength > 0 else "disabled",
                "strength": float(ewc_strength),
                "state_schema": ewc_state.get("schema") if ewc_strength > 0 else None,
            },
            "sampler": sampler_state_dict() if callable(sampler_state_dict) else None,
            "replay": {
                "samples_per_epoch": replay_count,
                "seed": replay_seed,
                "epoch_cursor": epoch_index + 1,
            },
        }
        checkpoint_ewc_state = ewc_state if ewc_strength > 0 else None
        checkpoint_replay_state = (
            replay_buffer.state_dict() if replay_buffer is not None else None
        )
        checkpoint_data_source_state = _read_data_source_state(data_stateful)
        if checkpoint_path is not None:
            save_native_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                training_state=checkpoint_training_state,
                tokenizer_metadata=tokenizer_metadata,
                base_fingerprint_manifest=base_fingerprint_manifest,
                continual_learning_state=checkpoint_ewc_state,
                replay_buffer_state=checkpoint_replay_state,
                data_source_state=checkpoint_data_source_state,
            )
        if checkpoint_callback is not None:
            checkpoint_callback(
                model=model,
                optimizer=optimizer,
                training_state=checkpoint_training_state,
                tokenizer_metadata=tokenizer_metadata,
                continual_learning_state=checkpoint_ewc_state,
                replay_buffer_state=checkpoint_replay_state,
                data_source_state=checkpoint_data_source_state,
                base_fingerprint_manifest=base_fingerprint_manifest,
            )
        if stop:
            break
    return {
        "global_step": global_step,
        "completed_epochs": len(history),
        "multi_round": validated_multi_round,
        "history": history,
        "diagnostic_history": diagnostic_history,
        "model": model,
        "optimizer": optimizer,
        "stopped_at_max_steps": stop,
        "checkpoint_may_be_stale": bool(stop and (checkpoint_path is not None or checkpoint_callback is not None)),
        "data_source_state_restored": data_source_state_restored,
        "data_source_preflight_performed": data_source_preflight_performed,
    }
