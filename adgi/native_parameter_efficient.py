"""Low-rank parameter-efficient adapters for ADGI Native Transformer evolution."""
from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    torch = nn = F = None
    _TORCH_IMPORT_ERROR = exc


def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for Native LoRA adapters") from _TORCH_IMPORT_ERROR


if torch is not None:
    class LoRALinear(nn.Module):
        """Frozen Linear plus trainable low-rank residual branch."""
        def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
            super().__init__()
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0 or rank > min(base.in_features, base.out_features):
                raise ValueError("rank must be an integer within the Linear layer dimensions")
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or alpha <= 0:
                raise ValueError("alpha must be a finite positive number")
            if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(float(dropout)) or not 0 <= dropout < 1:
                raise ValueError("dropout must be finite and in [0, 1)")
            self.base = base
            for parameter in self.base.parameters():
                parameter.requires_grad_(False)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / self.rank
            self.dropout = nn.Dropout(float(dropout))
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

        def forward(self, inputs):
            residual = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
            return self.base(inputs) + residual * self.scaling
else:
    class LoRALinear:
        def __init__(self, *args, **kwargs):
            _require_torch()


def _resolve_parent(model: Any, path: str):
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora_adapters(
    model: Any,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_suffixes: tuple[str, ...] = (
        "attention.q_proj", "attention.v_proj",
    ),
) -> dict[str, Any]:
    """Freeze the base model and replace selected Linear modules with LoRA layers."""
    _require_torch()
    if (not isinstance(target_suffixes, (tuple, list)) or not target_suffixes
            or any(not isinstance(x, str) or not x.strip() for x in target_suffixes)):
        raise ValueError("target_suffixes must be a non-empty sequence of module path suffixes")
    if (isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0):
        raise ValueError("rank must be a positive integer")
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not torch.isfinite(torch.tensor(float(alpha))).item() or alpha <= 0):
        raise ValueError("alpha must be finite and positive")
    if (isinstance(dropout, bool) or not isinstance(dropout, (int, float))
            or not torch.isfinite(torch.tensor(float(dropout))).item()
            or not 0 <= dropout < 1):
        raise ValueError("dropout must be finite and in [0, 1)")
    candidates = [
        (name, module) for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and any(name.endswith(suffix) for suffix in target_suffixes)
    ]
    if not candidates:
        raise ValueError("no Linear modules matched target_suffixes")
    # Validate every target before freezing or replacing anything. A bad rank
    # must not leave the caller's otherwise-usable base model frozen.
    for name, module in candidates:
        if rank > min(module.in_features, module.out_features):
            raise ValueError(
                f"rank {rank} exceeds target dimensions for {name}"
            )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    installed = []
    for name, linear in candidates:
        parent, leaf = _resolve_parent(model, name)
        setattr(parent, leaf, LoRALinear(linear, rank, alpha, dropout))
        installed.append(name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if trainable == 0:
        raise RuntimeError("LoRA injection produced no trainable parameters")
    return {
        "target_modules": installed,
        "rank": int(rank),
        "alpha": float(alpha),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
    }


def _validate_metadata(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return
    if isinstance(value, (list, tuple)):
        # Frozen dataclass configs may expose immutable tuples (for example
        # reserved_token_ids). They serialize as JSON arrays, so validate
        # their contents with the same recursive rules as lists.
        for index, item in enumerate(value):
            _validate_metadata(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            _validate_metadata(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} contains unsupported metadata type {type(value).__name__}")


def _validate_training_provenance(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("training_provenance must be a dictionary")
    _validate_metadata(value, "training_provenance")
    required = {"seed", "optimizer", "dataset_sha256", "code_revision", "training_steps"}
    if not required.issubset(value):
        raise ValueError(f"training_provenance must include: {sorted(required)}")
    if isinstance(value["seed"], bool) or not isinstance(value["seed"], int):
        raise ValueError("training_provenance.seed must be an integer")
    if not isinstance(value["optimizer"], str) or not value["optimizer"].strip():
        raise ValueError("training_provenance.optimizer must be a non-empty string")
    if not isinstance(value["dataset_sha256"], str) or re.fullmatch(r"[0-9a-fA-F]{64}", value["dataset_sha256"]) is None:
        raise ValueError("training_provenance.dataset_sha256 must be a 64-character SHA-256 digest")
    if not isinstance(value["code_revision"], str) or not value["code_revision"].strip():
        raise ValueError("training_provenance.code_revision must be a non-empty string")
    if (
        isinstance(value["training_steps"], bool)
        or not isinstance(value["training_steps"], int)
        or value["training_steps"] <= 0
    ):
        raise ValueError("training_provenance.training_steps must be a positive integer")
    return dict(value)


def _base_checkpoint_sha256(path: str | os.PathLike[str], model: Any) -> str:
    """Hash and verify the exact immutable base checkpoint loaded by this host model."""
    _require_torch()
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"base checkpoint does not exist: {checkpoint_path}")
    from .native_training import CHECKPOINT_SCHEMA
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("base checkpoint has an unsupported ADGI checkpoint schema")
    actual_config = getattr(getattr(model, "config", None), "to_dict", None)
    if not callable(actual_config) or payload.get("model_config") != actual_config():
        raise ValueError("base checkpoint model configuration does not match adapter host")
    saved_state = payload.get("model_state")
    if not isinstance(saved_state, dict):
        raise ValueError("base checkpoint model_state must be a mapping")
    host_base_state = {}
    for name, value in model.state_dict().items():
        if ".lora_A" in name or ".lora_B" in name:
            continue
        base_name = name.replace(".base.", ".")
        host_base_state[base_name] = value.detach().cpu()
    if set(host_base_state) != set(saved_state):
        raise ValueError("adapter host base parameter names do not match base checkpoint")
    for name, value in host_base_state.items():
        saved = saved_state[name]
        if not isinstance(saved, torch.Tensor) or not torch.equal(value, saved.detach().cpu()):
            raise ValueError(f"adapter host base parameter differs from checkpoint: {name}")
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_lora_adapter(
    path: str | os.PathLike[str],
    model: Any,
    *,
    base_checkpoint_path: str | os.PathLike[str],
    model_config: dict[str, Any],
    tokenizer_metadata: dict[str, Any],
    training_provenance: dict[str, Any],
) -> Path:
    """Save only LoRA tensors plus strict base-model identity metadata."""
    _require_torch()
    base_checkpoint_sha256 = _base_checkpoint_sha256(base_checkpoint_path, model)
    if (
        not isinstance(model_config, dict)
        or not isinstance(tokenizer_metadata, dict)
        or not isinstance(training_provenance, dict)
    ):
        raise TypeError("model_config, tokenizer_metadata and training_provenance must be dictionaries")
    _validate_metadata(model_config, "model_config")
    _validate_metadata(tokenizer_metadata, "tokenizer_metadata")
    training_provenance = _validate_training_provenance(training_provenance)
    actual_config = getattr(getattr(model, "config", None), "to_dict", None)
    if not callable(actual_config) or actual_config() != model_config:
        raise ValueError("model_config must match the adapter host model configuration")
    adapters = {
        name: {
            "A": module.lora_A.detach().cpu().clone(),
            "B": module.lora_B.detach().cpu().clone(),
            "rank": module.rank,
            "alpha": module.alpha,
            "dropout": module.dropout.p,
        }
        for name, module in model.named_modules() if isinstance(module, LoRALinear)
    }
    if not adapters:
        raise ValueError("model has no injected LoRA adapters")
    for name, row in adapters.items():
        if not torch.isfinite(row["A"]).all().item() or not torch.isfinite(row["B"]).all().item():
            raise ValueError(f"LoRA adapter contains non-finite values for {name}")
    payload = {
        "schema": "adgi-native-lora-adapter-v3",
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "model_config": model_config,
        "tokenizer_metadata": tokenizer_metadata,
        "training_provenance": training_provenance,
        "adapters": adapters,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def load_lora_adapter(
    path: str | os.PathLike[str],
    model: Any,
    *,
    base_checkpoint_path: str | os.PathLike[str],
    expected_model_config: dict[str, Any],
    expected_tokenizer_metadata: dict[str, Any],
    expected_training_provenance: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Load an adapter only onto its exact base checkpoint/config/tokenizer."""
    _require_torch()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != "adgi-native-lora-adapter-v3":
        raise ValueError("unsupported LoRA adapter schema")
    training_provenance = payload.get("training_provenance")
    if training_provenance is None:
        raise ValueError("LoRA adapter is missing training provenance")
    training_provenance = _validate_training_provenance(training_provenance)
    if expected_training_provenance is not None and training_provenance != expected_training_provenance:
        raise ValueError("LoRA adapter training provenance mismatch")
    actual_base_sha256 = _base_checkpoint_sha256(base_checkpoint_path, model)
    if payload.get("base_checkpoint_sha256") != actual_base_sha256:
        raise ValueError("LoRA adapter base checkpoint SHA-256 mismatch")
    actual_config = getattr(getattr(model, "config", None), "to_dict", None)
    if not callable(actual_config) or actual_config() != expected_model_config:
        raise ValueError("expected_model_config must match the adapter host model configuration")
    if payload.get("model_config") != expected_model_config:
        raise ValueError("LoRA adapter model configuration mismatch")
    if payload.get("tokenizer_metadata") != expected_tokenizer_metadata:
        raise ValueError("LoRA adapter tokenizer metadata mismatch")
    modules = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    saved = payload.get("adapters")
    if not isinstance(saved, dict) or set(saved) != set(modules):
        raise ValueError("LoRA adapter target modules do not match the model")
    prepared = {}
    for name, module in modules.items():
        row = saved[name]
        if not isinstance(row, dict):
            raise TypeError(f"LoRA adapter entry for {name} must be a mapping")
        rank, alpha = row.get("rank"), row.get("alpha")
        if isinstance(rank, bool) or rank != module.rank:
            raise ValueError(f"LoRA adapter rank mismatch for {name}")
        if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
                or not torch.isfinite(torch.tensor(float(alpha))).item()
                or float(alpha) != module.alpha):
            raise ValueError(f"LoRA adapter alpha mismatch for {name}")
        dropout = row.get("dropout")
        if (isinstance(dropout, bool) or not isinstance(dropout, (int, float))
                or not torch.isfinite(torch.tensor(float(dropout))).item()
                or not 0 <= float(dropout) < 1
                or float(dropout) != module.dropout.p):
            raise ValueError(f"LoRA adapter dropout mismatch for {name}")
        a, b = row.get("A"), row.get("B")
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            raise TypeError("LoRA adapter weights must be tensors")
        if a.shape != module.lora_A.shape or b.shape != module.lora_B.shape:
            raise ValueError(f"LoRA adapter tensor shape mismatch for {name}")
        if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            raise ValueError(f"LoRA adapter contains non-finite values for {name}")
        prepared[name] = (module, a, b)
    # Commit only after the entire artifact has passed validation. A malformed
    # later entry must never leave a partially updated model.
    with torch.no_grad():
        for module, a, b in prepared.values():
            module.lora_A.copy_(a)
            module.lora_B.copy_(b)
    return {
        "schema": payload["schema"],
        "target_modules": sorted(modules),
        "training_provenance": training_provenance,
        "base_checkpoint_sha256": actual_base_sha256,
    }
