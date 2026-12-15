"""Low-rank parameter-efficient adapters for ADGI Native Transformer evolution."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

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
            if rank <= 0 or rank > min(base.in_features, base.out_features):
                raise ValueError("rank must be within the Linear layer dimensions")
            if alpha <= 0 or not 0 <= dropout < 1:
                raise ValueError("alpha must be positive and dropout must be in [0, 1)")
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
    if not target_suffixes or any(not isinstance(x, str) or not x for x in target_suffixes):
        raise ValueError("target_suffixes must be non-empty module path suffixes")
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


def save_lora_adapter(
    path: str | os.PathLike[str],
    model: Any,
    *,
    base_checkpoint_sha256: str,
    model_config: dict[str, Any],
    tokenizer_metadata: dict[str, Any],
) -> Path:
    """Save only LoRA tensors plus strict base-model identity metadata."""
    _require_torch()
    if not isinstance(base_checkpoint_sha256, str) or len(base_checkpoint_sha256) != 64:
        raise ValueError("base_checkpoint_sha256 must be a SHA-256 hex digest")
    adapters = {
        name: {
            "A": module.lora_A.detach().cpu().clone(),
            "B": module.lora_B.detach().cpu().clone(),
            "rank": module.rank,
            "alpha": module.alpha,
        }
        for name, module in model.named_modules() if isinstance(module, LoRALinear)
    }
    if not adapters:
        raise ValueError("model has no injected LoRA adapters")
    payload = {
        "schema": "adgi-native-lora-adapter-v1",
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "model_config": model_config,
        "tokenizer_metadata": tokenizer_metadata,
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
    expected_base_checkpoint_sha256: str,
    expected_model_config: dict[str, Any],
    expected_tokenizer_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Load an adapter only onto its exact base checkpoint/config/tokenizer."""
    _require_torch()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != "adgi-native-lora-adapter-v1":
        raise ValueError("unsupported LoRA adapter schema")
    if payload.get("base_checkpoint_sha256") != expected_base_checkpoint_sha256:
        raise ValueError("LoRA adapter base checkpoint SHA-256 mismatch")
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
    return {"schema": payload["schema"], "target_modules": sorted(modules)}
