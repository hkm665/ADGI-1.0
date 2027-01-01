"""Sparse dynamic-capacity SwiGLU execution path.

This module delegates to the compact grouped-coordinate autograd operator.
Forward projection work is performed only over each row's selected prefix.
The custom backward preserves the exact router-probability VJP over the full
expandable support. Parameter/optimizer-state paging and GPU speed claims are
not part of this implementation.
"""
from __future__ import annotations

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc

from adgi.experimental_compact_dynamic_capacity_ffn import compact_router_st_swiglu_residual


def dynamic_capacity_swiglu_residual(
    residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities
):
    """Execute grouped sparse SwiGLU for 1/4, 1/2 or 3/4 prefix capacities.

    Forward and FFN parameter gradients use active prefix coordinates only.
    The router VJP still covers the full 3R/4 expandable support, including
    hard-inactive eligible coordinates, so the router can learn to grow.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    return compact_router_st_swiglu_residual(
        residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities
    )


__all__ = ["dynamic_capacity_swiglu_residual"]
