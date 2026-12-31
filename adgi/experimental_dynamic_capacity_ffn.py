"""Dense straight-through dynamic-capacity SwiGLU mechanics pilot.

This is an isolated research reference, not a sparse kernel and not wired into
NativeTransformer. The active mask selects the input coordinates to shared
gate/up projections and the output coordinates receiving the FFN residual
update. Dense GEMMs are intentionally retained to test semantics/gradients.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc


def dense_st_swiglu_residual(residual, ffn_input, gate_weight, up_weight, down_weight, st_mask):
    """Apply shared-basis SwiGLU with a hard-forward/soft-backward coordinate mask.

    Shapes:
      residual, ffn_input, st_mask: [..., R]
      gate_weight, up_weight: [H, R]
      down_weight: [R, H]

    Forward mask values must be binary. Inactive residual coordinates are
    preserved exactly in the forward pass. This intentionally uses dense
    operations and makes no sparse-compute claim.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    tensors = (residual, ffn_input, gate_weight, up_weight, down_weight, st_mask)
    if not all(isinstance(x, torch.Tensor) for x in tensors):
        raise TypeError("all inputs must be torch tensors")
    if residual.ndim < 2 or residual.shape != ffn_input.shape or residual.shape != st_mask.shape:
        raise ValueError("residual, ffn_input, and st_mask must share [..., R] shape")
    width = residual.shape[-1]
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate_weight and up_weight must share [H, R] shape")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down_weight must have shape [R, H]")
    if any(x.device != residual.device for x in tensors):
        raise ValueError("all tensors must share a device")
    if not all(x.is_floating_point() for x in tensors):
        raise TypeError("all tensors must be floating point")
    if not all(torch.isfinite(x).all().item() for x in tensors):
        raise ValueError("all tensors must be finite")
    hard_values = st_mask.detach()
    if not torch.all((hard_values == 0) | (hard_values == 1)).item():
        raise ValueError("st_mask forward values must be binary")

    masked_input = ffn_input * st_mask
    gate = F.linear(masked_input, gate_weight)
    up = F.linear(masked_input, up_weight)
    hidden = F.silu(gate) * up
    delta = F.linear(hidden, down_weight)
    return residual + st_mask * delta
