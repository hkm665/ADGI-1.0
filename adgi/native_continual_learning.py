"""Elastic Weight Consolidation utilities for continual Native Transformer learning.

This is an opt-in research primitive. It estimates diagonal Fisher importance
on a caller-selected anchor dataset and penalizes movement away from a prior
parameter snapshot. It does not silently alter the default training path.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc

from .native_training import _named_tensor_sha256, _prepare_batch


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for continual-learning utilities") from _TORCH_IMPORT_ERROR


def estimate_diagonal_fisher(
    model: Any,
    anchor_batches: Iterable[Mapping[str, Any]],
    *,
    max_batches: int | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Estimate diagonal empirical Fisher from per-example loss gradients."""
    _require_torch()
    if max_batches is not None and (
        isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches <= 0
    ):
        raise ValueError("max_batches must be a positive integer when supplied")
    if device is None:
        device = next(model.parameters()).device
    # Preserve mixed train/eval submodule states, not only the root flag.
    # model.eval() recursively changes every child; restoring only model.training
    # would silently turn intentionally frozen/eval submodules back to train mode.
    prior_module_modes = [(module, module.training) for module in model.modules()]
    prior_gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    trainable_parameters = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if not trainable_parameters:
        raise ValueError("Fisher estimation requires at least one trainable parameter")
    # EWC anchors are stored in FP32; hash the same canonical representation
    # so reduced-precision model parameters remain checkpoint-compatible.
    parameter_snapshot_sha256 = _named_tensor_sha256({
        name: parameter.detach().float() for name, parameter in trainable_parameters.items()
    })
    fisher = {
        name: torch.zeros_like(parameter, device=device, dtype=torch.float32)
        for name, parameter in trainable_parameters.items()
    }
    if not fisher:
        raise ValueError("Fisher estimation requires at least one trainable parameter")
    example_count = 0
    batch_count = 0
    model.eval()
    try:
        for batch in anchor_batches:
            if max_batches is not None and batch_count >= max_batches:
                break
            prepared = _prepare_batch(batch, device)
            batch_size = int(prepared["input_ids"].shape[0])
            for index in range(batch_size):
                sample = {
                    key: (
                        value[index:index + 1]
                        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size
                        else value
                    )
                    for key, value in prepared.items()
                }
                model.zero_grad(set_to_none=True)
                output = model(**sample)
                # Fisher importance should preserve task behavior, not the
                # auxiliary MoE balancing regularizer.
                loss = output.get("language_model_loss", output.get("loss"))
                if loss is None or not torch.isfinite(loss).item():
                    raise FloatingPointError("Fisher anchor loss is missing or non-finite")
                loss.backward()
                for name, parameter in model.named_parameters():
                    if name in fisher and parameter.grad is not None:
                        fisher[name].add_(parameter.grad.detach().float().pow(2))
                example_count += 1
            batch_count += 1
    finally:
        model.zero_grad(set_to_none=True)
        for name, parameter in model.named_parameters():
            if name in prior_gradients:
                parameter.grad = prior_gradients[name]
        # modules() is parent-before-child, so each child restores its own exact
        # flag after its parent train(flag) recursively touches descendants.
        for module, was_training in prior_module_modes:
            module.train(was_training)
    if example_count == 0:
        raise ValueError("Fisher anchor batches must contain at least one example")
    for value in fisher.values():
        value.div_(example_count)
        if not torch.isfinite(value).all().item():
            raise FloatingPointError("Fisher estimate contains non-finite values")
    return {
        "schema": "adgi-ewc-diagonal-fisher-v1",
        "batch_count": batch_count,
        "example_count": example_count,
        "fisher_objective": "language_model_loss",
        "parameter_snapshot_sha256": parameter_snapshot_sha256,
        "fisher": fisher,
    }

def capture_parameter_anchor(model: Any) -> dict[str, Any]:
    """Capture a detached FP32 parameter snapshot for a future consolidation task."""
    _require_torch()
    return {
        name: parameter.detach().float().clone()
        for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def ewc_penalty(
    model: Any,
    state: Mapping[str, Any],
    *,
    strength: float = 1.0,
) -> Any:
    """Return sum(F_i * (theta_i - theta*_i)^2), scaled by strength."""
    _require_torch()
    if (isinstance(strength, bool) or not isinstance(strength, (int, float))
            or not torch.isfinite(torch.tensor(float(strength))).item() or strength < 0):
        raise ValueError("strength must be a non-negative number")
    if state.get("schema") != "adgi-ewc-state-v1":
        raise ValueError("unsupported EWC state schema")
    fisher = state.get("fisher")
    anchor = state.get("anchor")
    declared_anchor_digest = state.get("anchor_sha256")
    if declared_anchor_digest is not None and declared_anchor_digest != _named_tensor_sha256(anchor):
        raise ValueError("EWC anchor SHA-256 does not match stored parameter tensors")
    if not isinstance(fisher, Mapping) or not isinstance(anchor, Mapping):
        raise ValueError("EWC state requires fisher and anchor mappings")
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(fisher) or set(parameters) != set(anchor):
        raise ValueError("EWC parameter names do not match the current model")
    total = None
    for name, parameter in parameters.items():
        importance, reference = fisher[name], anchor[name]
        if not isinstance(importance, torch.Tensor) or not isinstance(reference, torch.Tensor):
            raise TypeError("EWC tensors must be torch.Tensor values")
        if importance.shape != parameter.shape or reference.shape != parameter.shape:
            raise ValueError(f"EWC tensor shape mismatch for {name}")
        if not torch.isfinite(importance).all().item() or (importance < 0).any().item():
            raise ValueError(f"Fisher importance for {name} must be finite and non-negative")
        if not torch.isfinite(reference).all().item():
            raise ValueError(f"parameter anchor for {name} must be finite")
        term = (importance.to(parameter.device) * (parameter.float() - reference.to(parameter.device)).pow(2)).sum()
        total = term if total is None else total + term
    if total is None:
        raise ValueError("EWC requires at least one trainable parameter")
    return total * float(strength)


def build_ewc_state(model: Any, fisher_result: Mapping[str, Any]) -> dict[str, Any]:
    """Bind Fisher importance to the exact current parameter snapshot."""
    _require_torch()
    if fisher_result.get("schema") != "adgi-ewc-diagonal-fisher-v1":
        raise ValueError("unsupported Fisher result schema")
    fisher = fisher_result.get("fisher")
    if not isinstance(fisher, Mapping):
        raise ValueError("Fisher result must contain a mapping")
    anchor = capture_parameter_anchor(model)
    current_digest = _named_tensor_sha256(anchor)
    fisher_digest = fisher_result.get("parameter_snapshot_sha256")
    if fisher_digest is not None and fisher_digest != current_digest:
        raise ValueError("Fisher result was estimated from a different parameter snapshot")
    if set(anchor) != set(fisher):
        raise ValueError("Fisher parameter names do not match current model")
    for name, value in fisher.items():
        if not isinstance(value, torch.Tensor) or value.shape != anchor[name].shape:
            raise ValueError(f"invalid Fisher tensor for {name}")
        if not torch.isfinite(value).all().item() or (value < 0).any().item():
            raise ValueError(f"invalid Fisher values for {name}")
    return {
        "schema": "adgi-ewc-state-v1",
        "fisher": {name: value.detach().float().cpu().clone() for name, value in fisher.items()},
        "anchor": {name: value.detach().float().cpu().clone() for name, value in anchor.items()},
        "anchor_batch_count": int(fisher_result.get("batch_count", 0)),
        "anchor_sha256": current_digest,
        "fisher_objective": fisher_result.get("fisher_objective", "language_model_loss"),
    }
