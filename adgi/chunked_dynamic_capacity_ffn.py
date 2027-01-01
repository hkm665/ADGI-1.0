"""Sparse dynamic-capacity SwiGLU execution path.

The public experimental entry point uses grouped sparse prefix execution and
bounded hidden-dimension windows. The dense implementation is retained only
as a numerical reference in the separate experimental module.
"""
from __future__ import annotations

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc

from adgi.hidden_window_sparse_ffn import hidden_window_sparse_swiglu_residual


def dynamic_capacity_swiglu_residual(
    residual, ffn_input, gate_weight, up_weight, down_weight,
    hard_mask, probabilities, *, hidden_chunk_size: int = 128,
):
    """Run sparse active-prefix SwiGLU with bounded hidden activation workspace.

    Forward work is restricted to each row's active prefix and processes the
    FFN hidden dimension in windows. Backward recomputes hidden windows and
    returns exact parameter and router-probability gradients.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    return hidden_window_sparse_swiglu_residual(
        residual, ffn_input, gate_weight, up_weight, down_weight,
        hard_mask, probabilities, hidden_chunk_size=hidden_chunk_size,
    )


__all__ = ["dynamic_capacity_swiglu_residual"]
