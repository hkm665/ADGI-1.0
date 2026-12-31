"""Isolated RMSNorm variants for expandable-representation research.

These functions are reference semantics, not wired into NativeTransformer.
"""
from __future__ import annotations

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def rms_norm_for_active_blocks(residual, active_blocks, weight, *, block_size: int, eps: float = 1e-5, mode: str = "full"):
    """Normalize a [B,T,W] residual under full-width or active-subspace statistics.

    mode="full": denominator uses all W residual coordinates (current RMSNorm
    statistics); output remains full width and the sparse FFN applies its mask.

    mode="active": denominator uses only active coordinates at each position;
    inactive outputs are zero. A position with no active coordinates returns
    zeros. This changes normalization semantics and is not a drop-in replacement
    for the native full-width RMSNorm.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for the normalization prototype") from _TORCH_IMPORT_ERROR
    if not isinstance(residual, torch.Tensor) or residual.ndim != 3:
        raise ValueError("residual must be a [batch, sequence, width] tensor")
    if not residual.is_floating_point():
        raise TypeError("residual must have a floating-point dtype")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    batch, sequence, width = residual.shape
    if width <= 0 or width % block_size:
        raise ValueError("width must be positive and divisible by block_size")
    if not isinstance(active_blocks, torch.Tensor):
        raise TypeError("active_blocks must be a tensor")
    expected = (batch, sequence, width // block_size)
    if active_blocks.shape != expected or active_blocks.dtype != torch.bool:
        raise ValueError("active_blocks must be bool with shape [batch, sequence, width // block_size]")
    if not isinstance(weight, torch.Tensor) or weight.shape != (width,):
        raise ValueError("weight must be a [width] tensor")
    if active_blocks.device != residual.device or weight.device != residual.device:
        raise ValueError("all inputs must be on the same device")
    if weight.dtype != residual.dtype:
        raise ValueError("weight dtype must match residual dtype")
    if (isinstance(eps, bool) or not isinstance(eps, (int, float))
            or not torch.isfinite(torch.tensor(float(eps))).item() or eps <= 0):
        raise ValueError("eps must be a finite positive number")
    if mode not in ("full", "active"):
        raise ValueError("mode must be 'full' or 'active'")

    mask = active_blocks.repeat_interleave(block_size, dim=-1)
    if mode == "full":
        scale = torch.rsqrt(residual.float().square().mean(dim=-1, keepdim=True) + eps)
        return residual * scale.to(residual.dtype) * weight

    count = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
    squared = residual.float().square() * mask.to(torch.float32)
    scale = torch.rsqrt(squared.sum(dim=-1, keepdim=True) / count + eps)
    normalized = residual * scale.to(residual.dtype) * weight
    return normalized * mask.to(residual.dtype)
