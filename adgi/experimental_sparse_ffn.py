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
    residual,
    ffn_input,
    gate_weight,
    up_weight,
    down_weight,
    active_blocks,
    *,
    block_size: int,
):
    """Apply a position-wise sparse SwiGLU update to a separate residual stream.

    Args:
        residual: [batch, sequence, width] unnormalized residual stream.
        ffn_input: [batch, sequence, width] FFN input (e.g. RMSNorm(residual)).
        gate_weight/up_weight: [ffn_width, width], bias-free SwiGLU projections.
        down_weight: [width, ffn_width], bias-free output projection.
        active_blocks: bool [batch, sequence, width // block_size].
        block_size: number of adjacent coordinates in one selectable block.

    The mask selects both FFN input coordinates and residual output coordinates.
    The compact FFN reads selected columns from ffn_input and selected rows from
    down_weight; its update is added to the corresponding residual coordinates.
    Inactive residual coordinates pass through unchanged. Keeping residual and
    normalized FFN input separate matches a pre-norm Transformer block contract.
    This is a fixed-mask reference kernel, not a learned router.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for the sparse FFN prototype") from _TORCH_IMPORT_ERROR
    if not isinstance(residual, torch.Tensor) or residual.ndim != 3:
        raise ValueError("residual must be a [batch, sequence, width] tensor")
    if not isinstance(ffn_input, torch.Tensor) or ffn_input.shape != residual.shape:
        raise ValueError("ffn_input must match residual shape [batch, sequence, width]")
    if not all(isinstance(w, torch.Tensor) for w in (gate_weight, up_weight, down_weight)):
        raise TypeError("projection weights must be tensors")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    batch, sequence, width = residual.shape
    if width <= 0 or width % block_size:
        raise ValueError("width must be positive and divisible by block_size")
    if not isinstance(active_blocks, torch.Tensor):
        raise TypeError("active_blocks must be a tensor")
    if active_blocks.shape != (batch, sequence, width // block_size):
        raise ValueError("active_blocks must have shape [batch, sequence, width // block_size]")
    if active_blocks.dtype != torch.bool:
        raise ValueError("active_blocks must have bool dtype")
    tensors = (ffn_input, gate_weight, up_weight, down_weight, active_blocks)
    if any(t.device != residual.device for t in tensors):
        raise ValueError("all inputs and weights must be on the same device")
    if any(t.dtype != residual.dtype for t in (ffn_input, gate_weight, up_weight, down_weight)):
        raise ValueError("FFN input and projection weights must have the same dtype as residual")
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape:
        raise ValueError("gate_weight and up_weight must share [ffn_width, width] shape")
    ffn_width = gate_weight.shape[0]
    if gate_weight.shape[1] != width or down_weight.shape != (width, ffn_width):
        raise ValueError("down_weight must have shape [width, ffn_width]")

    flat_residual = residual.reshape(batch * sequence, width)
    flat_input = ffn_input.reshape(batch * sequence, width)
    flat_mask = active_blocks.reshape(batch * sequence, -1)
    rows = []
    for row_index in range(flat_residual.shape[0]):
        row = flat_residual[row_index]
        active_idx = flat_mask[row_index].repeat_interleave(block_size).nonzero(as_tuple=False).flatten()
        if active_idx.numel() == 0:
            rows.append(row)
            continue
        selected_input = flat_input[row_index].index_select(0, active_idx).unsqueeze(0)
        gate = F.linear(selected_input, gate_weight.index_select(1, active_idx))
        up = F.linear(selected_input, up_weight.index_select(1, active_idx))
        hidden = F.silu(gate) * up
        delta = F.linear(hidden, down_weight.index_select(0, active_idx)).squeeze(0)
        rows.append(row.index_add(0, active_idx, delta))
    return torch.stack(rows, dim=0).reshape(batch, sequence, width)


def block_sparse_swiglu_residual_grouped(
    residual,
    ffn_input,
    gate_weight,
    up_weight,
    down_weight,
    active_blocks,
    *,
    block_size: int,
):
    """Batch positions that share an identical block mask.

    This candidate reduces the number of compact GEMM launches from one per
    position to one per distinct mask. torch.unique/group-index construction and
    index/scatter costs remain part of the algorithm and must be timed. It is a
    research candidate, not a guaranteed faster kernel.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for the sparse FFN prototype") from _TORCH_IMPORT_ERROR
    if not isinstance(residual, torch.Tensor) or residual.ndim != 3:
        raise ValueError("residual must be a [batch, sequence, width] tensor")
    if not isinstance(ffn_input, torch.Tensor) or ffn_input.shape != residual.shape:
        raise ValueError("ffn_input must match residual shape [batch, sequence, width]")
    if not all(isinstance(w, torch.Tensor) for w in (gate_weight, up_weight, down_weight)):
        raise TypeError("projection weights must be tensors")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    batch, sequence, width = residual.shape
    if width <= 0 or width % block_size:
        raise ValueError("width must be positive and divisible by block_size")
    if not isinstance(active_blocks, torch.Tensor):
        raise TypeError("active_blocks must be a tensor")
    if active_blocks.shape != (batch, sequence, width // block_size):
        raise ValueError("active_blocks must have shape [batch, sequence, width // block_size]")
    if active_blocks.dtype != torch.bool:
        raise ValueError("active_blocks must have bool dtype")
    tensors = (ffn_input, gate_weight, up_weight, down_weight, active_blocks)
    if any(t.device != residual.device for t in tensors):
        raise ValueError("all inputs and weights must be on the same device")
    if any(t.dtype != residual.dtype for t in (ffn_input, gate_weight, up_weight, down_weight)):
        raise ValueError("FFN input and projection weights must have the same dtype as residual")
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape:
        raise ValueError("gate_weight and up_weight must share [ffn_width, width] shape")
    ffn_width = gate_weight.shape[0]
    if gate_weight.shape[1] != width or down_weight.shape != (width, ffn_width):
        raise ValueError("down_weight must have shape [width, ffn_width]")

    flat_residual = residual.reshape(batch * sequence, width)
    flat_input = ffn_input.reshape(batch * sequence, width)
    flat_mask = active_blocks.reshape(batch * sequence, -1)
    unique_masks, inverse = torch.unique(flat_mask, dim=0, return_inverse=True)
    updates = torch.zeros_like(flat_residual)
    for group_index in range(unique_masks.shape[0]):
        row_indices = (inverse == group_index).nonzero(as_tuple=False).flatten()
        active_idx = unique_masks[group_index].repeat_interleave(block_size).nonzero(as_tuple=False).flatten()
        if active_idx.numel() == 0:
            continue
        selected_input = flat_input.index_select(0, row_indices).index_select(1, active_idx)
        gate = F.linear(selected_input, gate_weight.index_select(1, active_idx))
        up = F.linear(selected_input, up_weight.index_select(1, active_idx))
        hidden = F.silu(gate) * up
        delta = F.linear(hidden, down_weight.index_select(0, active_idx))
        group_updates = torch.zeros(
            (row_indices.numel(), width), device=residual.device, dtype=residual.dtype
        ).scatter(1, active_idx.unsqueeze(0).expand(row_indices.numel(), -1), delta)
        updates = updates.index_copy(0, row_indices, group_updates)
    return (flat_residual + updates).reshape(batch, sequence, width)
