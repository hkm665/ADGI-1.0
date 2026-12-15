"""Training and safe checkpoint lifecycle for the ADGI-native Transformer."""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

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
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    max_steps: Optional[int] = None
    seed: int = 17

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


def _validated_ewc_checkpoint_state(value: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Validate and detach tensor-only EWC state for weights-only checkpoint IO."""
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
        f, a = fisher[name].detach().float().cpu().clone(), anchor[name].detach().float().cpu().clone()
        if f.shape != a.shape or not torch.isfinite(f).all().item() or (f < 0).any().item() or not torch.isfinite(a).all().item():
            raise ValueError(f"invalid EWC checkpoint tensors for {name}")
        clean_fisher[name], clean_anchor[name] = f, a
    batch_count = value.get("anchor_batch_count", 0)
    if isinstance(batch_count, bool) or not isinstance(batch_count, int) or batch_count <= 0:
        raise ValueError("EWC anchor_batch_count must be a positive integer")
    if not clean_fisher:
        raise ValueError("EWC checkpoint state must contain at least one parameter tensor")
    return {
        "schema": "adgi-ewc-state-v1",
        "fisher": clean_fisher,
        "anchor": clean_anchor,
        "anchor_batch_count": batch_count,
    }


def save_native_checkpoint(
    path: str | os.PathLike[str],
    model: Any,
    *,
    optimizer: Any = None,
    training_state: Optional[Mapping[str, Any]] = None,
    tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    continual_learning_state: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save model/optimizer state and safe, versioned metadata."""
    _require_torch()
    state = dict(training_state or {})
    tokenizer = dict(tokenizer_metadata or {})
    continual_state = _validated_ewc_checkpoint_state(continual_learning_state)
    _safe_metadata(state, "training_state")
    _safe_metadata(tokenizer, "tokenizer_metadata")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "training_state": state,
        "tokenizer_metadata": tokenizer,
        "continual_learning_state": continual_state,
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
) -> dict[str, Any]:
    """Load a checkpoint using PyTorch's restricted weights-only unpickler."""
    _require_torch()
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI checkpoint schema")
    expected_config = model.config.to_dict()
    if payload.get("model_config") != expected_config:
        raise ValueError("checkpoint model configuration does not match target model")
    # Validate all optional continual-learning tensors and caller identity
    # before mutating model or optimizer state.
    continual_state = _validated_ewc_checkpoint_state(
        payload.get("continual_learning_state")
    )
    training_metadata = payload.get("training_state", {})
    if not isinstance(training_metadata, Mapping):
        raise ValueError("checkpoint training_state must be a mapping")
    if require_ewc_state:
        continual_metadata = training_metadata.get("continual_learning", {})
        if not isinstance(continual_metadata, Mapping) or continual_metadata.get("method") != "ewc-diagonal-fisher":
            raise ValueError("resume checkpoint does not record an active EWC run")
        if continual_state is None:
            raise ValueError("resume checkpoint is missing its EWC consolidation state")
    if continual_state is not None:
        target_parameters = {
            name: parameter for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if set(target_parameters) != set(continual_state["fisher"]):
            raise ValueError("EWC checkpoint parameter names do not match target model")
        for name, parameter in target_parameters.items():
            if (continual_state["fisher"][name].shape != parameter.shape
                    or continual_state["anchor"][name].shape != parameter.shape):
                raise ValueError(f"EWC checkpoint tensor shape does not match target model for {name}")
    if expected_ewc_state is not None and continual_state is not None:
        expected_clean = _validated_ewc_checkpoint_state(expected_ewc_state)
        if expected_clean is None or set(expected_clean["fisher"]) != set(continual_state["fisher"]):
            raise ValueError("supplied EWC state differs from the checkpoint consolidation state")
        for key in continual_state["fisher"]:
            if not torch.equal(expected_clean["fisher"][key], continual_state["fisher"][key]):
                raise ValueError("supplied EWC state differs from the checkpoint consolidation state")
            if not torch.equal(expected_clean["anchor"][key], continual_state["anchor"][key]):
                raise ValueError("supplied EWC state differs from the checkpoint consolidation state")
    model_state = payload.get("model_state")
    if not isinstance(model_state, dict):
        raise ValueError("checkpoint model_state must be a mapping")
    model.load_state_dict(model_state, strict=True)
    if optimizer is not None:
        optimizer_state = payload.get("optimizer_state")
        if not isinstance(optimizer_state, dict):
            raise ValueError("checkpoint does not contain optimizer state")
        optimizer.load_state_dict(optimizer_state)
    return {
        "training_state": payload.get("training_state", {}),
        "tokenizer_metadata": payload.get("tokenizer_metadata", {}),
        "continual_learning_state": continual_state,
        "schema": payload["schema"],
    }


def _prepare_batch(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    if not isinstance(batch, Mapping) or "input_ids" not in batch:
        raise TypeError("each training batch must be a mapping containing input_ids")
    prepared = {}
    allowed = {
        "input_ids", "attention_mask", "labels",
        "context_input_ids", "context_type_ids", "context_attention_mask",
    }
    unknown = set(batch) - allowed
    if unknown:
        raise ValueError(f"unsupported batch fields: {sorted(unknown)}")
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"batch field {key} must be a torch.Tensor")
        prepared[key] = value.to(device)
    if "labels" not in prepared:
        prepared["labels"] = prepared["input_ids"]
    return prepared


def evaluate_native_transformer(
    model: Any,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: Any = None,
) -> dict[str, float | int]:
    """Evaluate mean next-token loss without changing the caller's train/eval mode."""
    _require_torch()
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_loss = 0.0
    count = 0
    try:
        with torch.no_grad():
            for batch in batches:
                output = model(**_prepare_batch(batch, device))
                loss = output.get("loss")
                if loss is None or not torch.isfinite(loss).item():
                    raise FloatingPointError("evaluation produced a missing or non-finite loss")
                total_loss += float(loss.item())
                count += 1
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation batches must not be empty")
    return {"loss": total_loss / count, "batch_count": count}


def train_native_transformer(
    model: Any,
    train_batches: Iterable[Mapping[str, Any]],
    *,
    config: NativeTrainingConfig = NativeTrainingConfig(),
    validation_batches: Optional[Iterable[Mapping[str, Any]]] = None,
    optimizer: Any = None,
    checkpoint_path: Optional[str | os.PathLike[str]] = None,
    resume_from: Optional[str | os.PathLike[str]] = None,
    tokenizer_metadata: Optional[Mapping[str, Any]] = None,
    device: Any = None,
    ewc_state: Optional[Mapping[str, Any]] = None,
    ewc_strength: float = 0.0,
) -> dict[str, Any]:
    """Train with AdamW, optional EWC consolidation, validation and resumable checkpoints.

    Batches must be re-iterable when epochs > 1. Checkpoints are written at epoch
    boundaries, so resume starts at the next complete epoch.
    """
    _require_torch()
    config.validate()
    if (isinstance(ewc_strength, bool) or not isinstance(ewc_strength, (int, float))
            or not math.isfinite(float(ewc_strength)) or ewc_strength < 0):
        raise ValueError("ewc_strength must be a finite non-negative number")
    if ewc_strength > 0 and ewc_state is None and resume_from is None:
        raise ValueError("ewc_state is required when starting a new EWC run")
    if device is None:
        device = next(model.parameters()).device
    model.to(device)
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if resume_from is not None:
        restored = load_native_checkpoint(
            resume_from, model, optimizer=optimizer, map_location=device,
            expected_ewc_state=ewc_state if ewc_strength > 0 else None,
            require_ewc_state=ewc_strength > 0 and ewc_state is None,
        )
        if tokenizer_metadata is not None and dict(restored["tokenizer_metadata"]) != dict(tokenizer_metadata):
            raise ValueError("checkpoint tokenizer/data metadata does not match the requested training corpus")
        prior_state = restored["training_state"]
        if ewc_strength > 0 and ewc_state is None:
            prior_cl = prior_state.get("continual_learning", {})
            if prior_cl.get("method") != "ewc-diagonal-fisher":
                raise ValueError("resume checkpoint does not record an active EWC run")
            saved_ewc_state = restored.get("continual_learning_state")
            if saved_ewc_state is None:
                raise ValueError("resume checkpoint is missing its EWC consolidation state")
            ewc_state = saved_ewc_state
        start_epoch = int(prior_state.get("completed_epochs", 0))
        global_step = int(prior_state.get("global_step", 0))
        history = list(prior_state.get("history", []))
    else:
        torch.manual_seed(config.seed)
        start_epoch = 0
        global_step = 0
        history = []
    if config.epochs + start_epoch <= start_epoch:
        raise ValueError("no training epochs requested")
    if config.epochs > 1 and iter(train_batches) is train_batches:
        raise TypeError("train_batches must be re-iterable when epochs > 1")

    model.train()
    stop = False
    for epoch_index in range(start_epoch, start_epoch + config.epochs):
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        epoch_loss = 0.0
        epoch_language_model_loss = 0.0
        epoch_ewc_penalty = 0.0
        batch_count = 0
        for batch in train_batches:
            prepared = _prepare_batch(batch, device)
            output = model(**prepared)
            loss = output.get("loss")
            if loss is None or not torch.isfinite(loss).item():
                raise FloatingPointError("training produced a missing or non-finite loss")
            language_model_loss = loss
            penalty = torch.zeros((), device=loss.device, dtype=loss.dtype)
            if ewc_strength > 0:
                from .native_continual_learning import ewc_penalty
                penalty = ewc_penalty(model, ewc_state, strength=ewc_strength)
                loss = loss + penalty
            (loss / config.gradient_accumulation_steps).backward()
            pending += 1
            batch_count += 1
            epoch_loss += float(loss.detach().item())
            epoch_language_model_loss += float(language_model_loss.detach().item())
            epoch_ewc_penalty += float(penalty.detach().item())
            if pending == config.gradient_accumulation_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pending = 0
                if config.max_steps is not None and global_step >= config.max_steps:
                    stop = True
                    break
        if pending:
            correction = config.gradient_accumulation_steps / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        if batch_count == 0:
            raise ValueError("training batches must not be empty")
        record: dict[str, Any] = {
            "epoch": epoch_index + 1,
            "train_loss": epoch_loss / batch_count,
            "language_model_loss": epoch_language_model_loss / batch_count,
            "ewc_penalty": epoch_ewc_penalty / batch_count,
            "batch_count": batch_count,
            "global_step": global_step,
        }
        if validation_batches is not None:
            record["validation"] = evaluate_native_transformer(
                model, validation_batches, device=device
            )
            model.train()
        history.append(record)
        if checkpoint_path is not None:
            save_native_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                training_state={
                    "completed_epochs": epoch_index + 1,
                    "global_step": global_step,
                    "history": history,
                    "training_config": asdict(config),
                    "continual_learning": {
                        "method": "ewc-diagonal-fisher" if ewc_strength > 0 else "disabled",
                        "strength": float(ewc_strength),
                        "state_schema": ewc_state.get("schema") if ewc_strength > 0 else None,
                    },
                },
                tokenizer_metadata=tokenizer_metadata,
                continual_learning_state=ewc_state if ewc_strength > 0 else None,
            )
        if stop:
            break
    return {
        "global_step": global_step,
        "completed_epochs": len(history),
        "history": history,
        "model": model,
        "optimizer": optimizer,
    }
