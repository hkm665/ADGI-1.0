"""Read-only Layer-wise Cognitive State Interface (LCSI) for ADGI Native Transformer.

LCSI is an opt-in adapter. Load the ordinary base checkpoint first, then inject
LCSI and load its separately versioned adapter artifact. It never writes state.
"""
from __future__ import annotations

import os
import re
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


LCSI_STATE_TYPES = (
    "task_objective",
    "dialogue_constraint",
    "entity_reference",
    "evidence_status",
    "temporal_scope",
    "uncertainty",
    "user_preference",
    "other_validated_state",
)
LCSI_STATE_TYPE_IDS = {name: index for index, name in enumerate(LCSI_STATE_TYPES)}


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for Native LCSI") from _TORCH_IMPORT_ERROR


if torch is not None:
    class LCSIStateEncoder(nn.Module):
        """Pool tokenized state records and add learned channel/type embeddings."""

        def __init__(
            self,
            *,
            vocab_size: int,
            d_model: int,
            num_state_types: int = 8,
            max_state_records: int = 32,
            max_state_tokens: int = 256,
        ):
            super().__init__()
            dimensions = (vocab_size, d_model, num_state_types, max_state_records, max_state_tokens)
            if any(isinstance(value, bool) or not isinstance(value, int) for value in dimensions):
                raise TypeError("LCSI encoder dimensions and budgets must be integers")
            if min(dimensions) <= 0:
                raise ValueError("LCSI encoder dimensions and budgets must be positive")
            self.vocab_size = int(vocab_size)
            self.d_model = int(d_model)
            self.num_state_types = int(num_state_types)
            self.max_state_records = int(max_state_records)
            self.max_state_tokens = int(max_state_tokens)
            self.type_embedding = nn.Embedding(num_state_types, d_model)
            self.position_embedding = nn.Embedding(max_state_tokens, d_model)
            self.pool_key = nn.Linear(d_model, d_model, bias=False)
            self.pool_query = nn.Parameter(torch.empty(d_model))
            nn.init.normal_(self.pool_query, mean=0.0, std=d_model ** -0.5)
            self.norm = nn.LayerNorm(d_model)

        def forward(
            self,
            token_embedding: nn.Embedding,
            input_ids: Any,
            token_mask: Any,
            type_ids: Any,
            state_mask: Any,
        ):
            if input_ids.ndim != 3:
                raise ValueError("cognitive_state_input_ids must be [batch, records, tokens]")
            if input_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("cognitive_state_input_ids must be integer")
            if token_embedding.num_embeddings != self.vocab_size or token_embedding.embedding_dim != self.d_model:
                raise ValueError("shared token embedding does not match the LCSI encoder")
            batch, records, token_count = input_ids.shape
            if records == 0 or records > self.max_state_records:
                raise ValueError("cognitive state record count is outside the configured budget")
            if token_count == 0 or token_count > self.max_state_tokens:
                raise ValueError("cognitive state token count is outside the configured budget")
            if token_mask.shape != input_ids.shape or token_mask.dtype != torch.bool:
                raise ValueError("cognitive_state_token_mask must be boolean and match input_ids")
            if type_ids.shape != (batch, records) or state_mask.shape != (batch, records):
                raise ValueError("cognitive state type and validity masks must be [batch, records]")
            if type_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("cognitive_state_type_ids must be integer")
            if state_mask.dtype != torch.bool:
                raise ValueError("cognitive_state_mask must be boolean")
            tensors = (token_mask, type_ids, state_mask)
            if any(value.device != input_ids.device for value in tensors):
                raise ValueError("all cognitive state tensors must share a device")
            if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.vocab_size):
                raise ValueError("cognitive state token ID outside vocabulary")
            if type_ids.numel() and (type_ids.min() < 0 or type_ids.max() >= self.num_state_types):
                raise ValueError("cognitive state type ID outside configured channels")
            if state_mask.any() and not token_mask.any(dim=-1)[state_mask].all().item():
                raise ValueError("active cognitive state records require at least one valid token")
            safe_ids = input_ids.masked_fill(~token_mask, 0)
            positions = torch.arange(token_count, device=input_ids.device)
            embedded = (
                token_embedding(safe_ids)
                + self.position_embedding(positions)[None, None, :, :]
            )
            pool_mask = token_mask.clone()
            empty_records = ~pool_mask.any(dim=-1)
            pool_mask[empty_records, 0] = True
            scores = torch.einsum(
                "bnld,d->bnl", self.pool_key(embedded), self.pool_query
            ) / (self.d_model ** 0.5)
            scores = scores.masked_fill(~pool_mask, float("-inf"))
            weights = torch.softmax(scores.float(), dim=-1).to(embedded.dtype)
            pooled = torch.sum(embedded * weights.unsqueeze(-1), dim=2)
            vectors = self.norm(pooled + self.type_embedding(type_ids))
            vectors = vectors * state_mask.unsqueeze(-1).to(vectors.dtype)
            return vectors


    class LayerWiseCognitiveStateInterface(nn.Module):
        """Cross-attend token states to typed cognitive state with a zero-init gate."""

        def __init__(self, d_model: int, n_heads: int):
            super().__init__()
            if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
                raise ValueError("LCSI d_model must be divisible by positive n_heads")
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.head_dim = d_model // n_heads
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.gate = nn.Parameter(torch.zeros(()))

        def forward(self, hidden_states: Any, state_vectors: Any, state_mask: Any):
            if hidden_states.ndim != 3 or state_vectors.ndim != 3:
                raise ValueError("LCSI hidden states and state vectors must be rank-3")
            batch, tokens, width = hidden_states.shape
            if width != self.d_model or state_vectors.shape[0] != batch or state_vectors.shape[2] != width:
                raise ValueError("LCSI state vector shape does not match hidden states")
            if state_mask.shape != state_vectors.shape[:2] or state_mask.dtype != torch.bool:
                raise ValueError("LCSI state mask must be boolean and match state vectors")
            if state_vectors.device != hidden_states.device or state_mask.device != hidden_states.device:
                raise ValueError("LCSI hidden states and state tensors must share a device")
            has_state = state_mask.any(dim=1)
            if not has_state.any().item():
                return hidden_states
            valid_vectors = state_vectors[state_mask]
            if not torch.isfinite(valid_vectors).all().item():
                raise ValueError("active LCSI state vectors must be finite")
            # Replace padded values before projection; masked NaNs must not leak
            # through matrix multiplication or contaminate attention scores.
            safe_vectors = state_vectors.masked_fill(~state_mask.unsqueeze(-1), 0)
            safe_mask = state_mask.clone()
            empty_rows = ~has_state
            safe_mask[empty_rows, 0] = True
            safe_vectors[empty_rows, 0, :] = 0
            q = self.q_proj(hidden_states).view(batch, tokens, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(safe_vectors).view(batch, -1, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(safe_vectors).view(batch, -1, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            scores = scores.masked_fill(~safe_mask[:, None, None, :], float("-inf"))
            probabilities = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            attended = torch.matmul(probabilities, v).transpose(1, 2).contiguous().view(batch, tokens, width)
            delta = self.o_proj(attended) * has_state[:, None, None].to(hidden_states.dtype)
            return hidden_states + torch.tanh(self.gate) * delta


    class NativeLCSIAdapter(nn.Module):
        """Shared typed-state encoder plus explicitly selected block readers."""

        def __init__(
            self,
            *,
            vocab_size: int,
            d_model: int,
            layers: tuple[int, ...],
            n_heads: int,
            num_state_types: int = 8,
            max_state_records: int = 32,
            max_state_tokens: int = 256,
        ):
            super().__init__()
            if not layers or len(set(layers)) != len(layers) or any(x < 0 for x in layers):
                raise ValueError("LCSI layers must be unique non-negative indices")
            self.layers = tuple(sorted(int(x) for x in layers))
            self.num_state_types = int(num_state_types)
            self.max_state_records = int(max_state_records)
            self.max_state_tokens = int(max_state_tokens)
            self.n_heads = int(n_heads)
            self.state_encoder = LCSIStateEncoder(
                vocab_size=vocab_size, d_model=d_model,
                num_state_types=num_state_types,
                max_state_records=max_state_records,
                max_state_tokens=max_state_tokens,
            )
            self.readers = nn.ModuleDict({
                str(index): LayerWiseCognitiveStateInterface(d_model, n_heads)
                for index in self.layers
            })

        def encode(self, token_embedding, input_ids, token_mask, type_ids, state_mask):
            return self.state_encoder(token_embedding, input_ids, token_mask, type_ids, state_mask)

        def reader(self, layer_index: int):
            return self.readers[str(layer_index)] if str(layer_index) in self.readers else None
else:
    class LCSIStateEncoder:
        def __init__(self, *args, **kwargs):
            _require_torch()

    class LayerWiseCognitiveStateInterface:
        def __init__(self, *args, **kwargs):
            _require_torch()

    class NativeLCSIAdapter:
        def __init__(self, *args, **kwargs):
            _require_torch()


def inject_lcsi(
    model: Any,
    *,
    layers: tuple[int, ...] | None = None,
    n_heads: int = 4,
    num_state_types: int = 8,
    max_state_records: int = 32,
    max_state_tokens: int = 256,
) -> dict[str, Any]:
    """Attach the opt-in LCSI read path after loading the ordinary base checkpoint."""
    _require_torch()
    if getattr(model, "lcsi", None) is not None:
        raise ValueError("LCSI is already installed on this model")
    if layers is None:
        layers = (len(model.layers) - 1,)
    if not isinstance(layers, (tuple, list)) or not layers:
        raise ValueError("layers must select at least one Transformer block")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in layers):
        raise ValueError("LCSI layer indices must be integers")
    normalized = tuple(sorted(set(layers)))
    if len(normalized) != len(layers) or any(
        index < 0 or index >= len(model.layers) for index in normalized
    ):
        raise ValueError("LCSI layer selection contains duplicate or out-of-range indices")
    integer_options = (num_state_types, max_state_records, max_state_tokens)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_options):
        raise TypeError("LCSI state type count and budgets must be integers")
    if any(value <= 0 for value in integer_options):
        raise ValueError("LCSI state type count and budgets must be positive")
    if isinstance(n_heads, bool) or not isinstance(n_heads, int) or n_heads <= 0:
        raise ValueError("n_heads must be a positive integer")
    if model.config.d_model % n_heads:
        raise ValueError("LCSI n_heads must divide model d_model")
    adapter = NativeLCSIAdapter(
        vocab_size=model.config.vocab_size,
        d_model=model.config.d_model,
        layers=normalized,
        n_heads=n_heads,
        num_state_types=num_state_types,
        max_state_records=max_state_records,
        max_state_tokens=max_state_tokens,
    )
    model.add_module("lcsi", adapter)
    return {
        "layers": list(normalized),
        "n_heads": n_heads,
        "num_state_types": num_state_types,
        "max_state_records": max_state_records,
        "max_state_tokens": max_state_tokens,
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
    }


def configure_lcsi_trainability(model: Any, *, train_base: bool = False) -> dict[str, int]:
    """Set an explicit optimization boundary for LCSI experiments.

    By default only the separately versioned LCSI adapter is trainable; the
    shared Native token embeddings and Transformer checkpoint remain frozen.
    Set train_base=True only for an explicitly planned joint fine-tuning run.
    """
    _require_torch()
    if getattr(model, "lcsi", None) is None:
        raise ValueError("install LCSI before configuring its trainability")
    if not isinstance(train_base, bool):
        raise TypeError("train_base must be a boolean")
    adapter_parameter_ids = {id(parameter) for parameter in model.lcsi.parameters()}
    adapter_count = 0
    base_count = 0
    for parameter in model.parameters():
        is_adapter = id(parameter) in adapter_parameter_ids
        parameter.requires_grad_(is_adapter or train_base)
        if is_adapter:
            adapter_count += parameter.numel()
        else:
            base_count += parameter.numel()
    if adapter_count == 0:
        raise ValueError("LCSI adapter has no trainable parameters")
    return {
        "adapter_parameters": adapter_count,
        "base_parameters": base_count,
        "trainable_parameters": adapter_count + (base_count if train_base else 0),
        "base_frozen": int(not train_base),
    }


def _validate_metadata(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not torch.isfinite(torch.tensor(value)).item():
            raise ValueError(f"{path} contains a non-finite number")
        return
    if isinstance(value, (list, tuple)):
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


def save_lcsi_adapter(
    path: str | os.PathLike[str],
    model: Any,
    *,
    base_checkpoint_sha256: str,
    model_config: dict[str, Any],
    tokenizer_metadata: dict[str, Any],
) -> Path:
    """Save LCSI-only tensors bound to the exact base checkpoint contract."""
    _require_torch()
    if getattr(model, "lcsi", None) is None:
        raise ValueError("model has no installed LCSI adapter")
    if not isinstance(base_checkpoint_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", base_checkpoint_sha256) is None:
        raise ValueError("base_checkpoint_sha256 must be a SHA-256 hex digest")
    if model_config != model.config.to_dict():
        raise ValueError("model_config must match the host model configuration")
    if not isinstance(tokenizer_metadata, dict):
        raise TypeError("tokenizer_metadata must be a dictionary")
    _validate_metadata(tokenizer_metadata, "tokenizer_metadata")
    tensors = {key: value.detach().cpu().clone() for key, value in model.lcsi.state_dict().items()}
    if any(not torch.isfinite(value).all().item() for value in tensors.values()):
        raise ValueError("LCSI adapter contains non-finite parameters")
    payload = {
        "schema": "adgi-native-lcsi-adapter-v1",
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "model_config": model_config,
        "tokenizer_metadata": tokenizer_metadata,
        "adapter_config": {
            "layers": list(model.lcsi.layers),
            "n_heads": model.lcsi.n_heads,
            "num_state_types": model.lcsi.num_state_types,
            "max_state_records": model.lcsi.max_state_records,
            "max_state_tokens": model.lcsi.max_state_tokens,
        },
        "adapter_state": tensors,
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


def load_lcsi_adapter(
    path: str | os.PathLike[str],
    model: Any,
    *,
    expected_base_checkpoint_sha256: str,
    expected_model_config: dict[str, Any],
    expected_tokenizer_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Validate an entire LCSI artifact before applying any adapter tensor."""
    _require_torch()
    if getattr(model, "lcsi", None) is None:
        raise ValueError("install LCSI after loading the base checkpoint before loading its adapter")
    if not isinstance(expected_base_checkpoint_sha256, str) or re.fullmatch(
        r"[0-9a-fA-F]{64}", expected_base_checkpoint_sha256
    ) is None:
        raise ValueError("expected_base_checkpoint_sha256 must be a SHA-256 hex digest")
    if not isinstance(expected_model_config, dict) or not isinstance(expected_tokenizer_metadata, dict):
        raise TypeError("expected model config and tokenizer metadata must be dictionaries")
    _validate_metadata(expected_tokenizer_metadata, "expected_tokenizer_metadata")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != "adgi-native-lcsi-adapter-v1":
        raise ValueError("unsupported LCSI adapter schema")
    if payload.get("base_checkpoint_sha256") != expected_base_checkpoint_sha256:
        raise ValueError("LCSI base checkpoint SHA-256 mismatch")
    if expected_model_config != model.config.to_dict() or payload.get("model_config") != expected_model_config:
        raise ValueError("LCSI model configuration mismatch")
    if payload.get("tokenizer_metadata") != expected_tokenizer_metadata:
        raise ValueError("LCSI tokenizer metadata mismatch")
    expected_adapter_config = {
        "layers": list(model.lcsi.layers),
        "n_heads": model.lcsi.n_heads,
        "num_state_types": model.lcsi.num_state_types,
        "max_state_records": model.lcsi.max_state_records,
        "max_state_tokens": model.lcsi.max_state_tokens,
    }
    if payload.get("adapter_config") != expected_adapter_config:
        raise ValueError("LCSI adapter configuration mismatch")
    saved = payload.get("adapter_state")
    current = model.lcsi.state_dict()
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError("LCSI adapter tensor names do not match the installed interface")
    for name, value in saved.items():
        if not isinstance(value, torch.Tensor) or value.shape != current[name].shape:
            raise ValueError(f"LCSI adapter tensor shape mismatch for {name}")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"LCSI adapter contains non-finite values for {name}")
    model.lcsi.load_state_dict(saved, strict=True)
    return {"schema": payload["schema"], "layers": list(model.lcsi.layers)}
