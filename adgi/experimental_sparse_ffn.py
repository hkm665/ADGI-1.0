"""Isolated reference kernel for position-wise block-sparse SwiGLU residual updates.

This is an experimental correctness prototype, not wired into NativeTransformer.
It uses compact per-position linear operations (not mask-only dense GEMMs).
The Python loop is intentionally a reference implementation; it is not expected
to be faster on accelerators until grouped/batched sparse kernels are added.
"""
from __future__ import annotations

try:
    import torch
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - exercised in no-torch installs
    torch = F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def block_sparse_swiglu_residual(
    x,
    gate_weight,
    up_weight,
    down_weight,
    active_blocks,
    *,
    block_size: int,
):
    """Apply SwiGLU only to selected coordinate blocks at each sequence position.

    Args:
        x: [batch, sequence, width] residual state.
        gate_weight/up_weight: [ffn_width, width], bias-free SwiGLU projections.
        down_weight: [width, ffn_width], bias-free output projection.
        active_blocks: bool [batch, sequence, width // block_size].
        block_size: number of adjacent coordinates in one selectable block.

    The selected coordinates are both the FFN input coordinates and the output
    coordinates receiving the FFN update. All other residual coordinates pass
    through unchanged. The selected submatrices are gathered before each linear
    operation, so this is not merely a dense operation with a zero mask.

    The active mask is discrete and treated as non-differentiable. This function
    tests fixed-mask semantics; it does not implement a learned router.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for the sparse FFN prototype") from _TORCH_IMPORT_ERROR
    if not isinstance(x, torch.Tensor) or x.ndim != 3:
        raise ValueError("x must be a [batch, sequence, width] tensor")
    if not all(isinstance(w, torch.Tensor) for w in (gate_weight, up_weight, down_weight)):
        raise TypeError("projection weights must be tensors")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    batch, sequence, width = x.shape
    if width <= 0 or width % block_size:
        raise ValueError("width must be positive and divisible by block_size")
    if not isinstance(active_blocks, torch.Tensor):
        raise TypeError("active_blocks must be a tensor")
    if active_blocks.shape != (batch, sequence, width // block_size):
        raise ValueError("active_blocks must have shape [batch, sequence, width // block_size]")
    if active_blocks.dtype != torch.bool:
        raise ValueError("active_blocks must have bool dtype")
    tensors = (gate_weight, up_weight, down_weight, active_blocks)
    if any(t.device != x.device for t in tensors):
        raise ValueError("all inputs and weights must be on the same device")
    if any(w.dtype != x.dtype for w in (gate_weight, up_weight, down_weight)):
        raise ValueError("projection weights must have the same dtype as x")
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape:
        raise ValueError("gate_weight and up_weight must share [ffn_width, width] shape")
    ffn_width = gate_weight.shape[0]
    if gate_weight.shape[1] != width or down_weight.shape != (width, ffn_width):
        raise ValueError("down_weight must have shape [width, ffn_width]")

    flat_x = x.reshape(batch * sequence, width)
    flat_mask = active_blocks.reshape(batch * sequence, -1)
    rows = []
    for row_index in range(flat_x.shape[0]):
        row = flat_x[row_index]
        active_idx = flat_mask[row_index].repeat_interleave(block_size).nonzero(as_tuple=False).flatten()
        if active_idx.numel() == 0:
            rows.append(row)
            continue
        selected_input = row.index_select(0, active_idx).unsqueeze(0)
        gate = F.linear(selected_input, gate_weight.index_select(1, active_idx))
        up = F.linear(selected_input, up_weight.index_select(1, active_idx))
        hidden = F.silu(gate) * up
        delta = F.linear(hidden, down_weight.index_select(0, active_idx)).squeeze(0)
        updated = row.index_add(0, active_idx, delta)
        rows.append(updated)
    return torch.stack(rows, dim=0).reshape(batch, sequence, width)
