"""Exact chunked SwiGLU projections for dynamic prefix capacities.

Input-coordinate chunks are accumulated BEFORE SiLU and multiplication, because
the gate/up projections are reductions over the complete active input width.
Output-coordinate chunks are computed only after the complete hidden state.
This preserves the dense operator's mathematical graph while bounding each
projection's temporary workspace.

This is a correctness/reference implementation. It does not offload or shard
model weights, and Python chunk loops may be slower than dense GEMMs.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
except ImportError as exc:  # pragma: no cover
    torch = None
    F = None
    checkpoint = None
    _TORCH_IMPORT_ERROR = exc


def _chunked_linear_sum(x, weight, chunk_size, *, use_checkpoint):
    """Compute x @ weight.T by input-coordinate chunks, accumulating sums."""
    pieces = []
    for start in range(0, x.shape[-1], chunk_size):
        stop = min(start + chunk_size, x.shape[-1])
        x_part = x[..., start:stop]
        w_part = weight[:, start:stop]
        if use_checkpoint and torch.is_grad_enabled() and (
            x_part.requires_grad or w_part.requires_grad
        ):
            part = checkpoint(
                lambda a, b: F.linear(a, b), x_part, w_part, use_reentrant=False
            )
        else:
            part = F.linear(x_part, w_part)
        pieces.append(part)
    if not pieces:
        raise ValueError("active input width must be positive")
    total = pieces[0]
    for part in pieces[1:]:
        total = total + part
    return total


def _validate(residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask):
    tensors = (residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all inputs must be torch tensors")
    if residual.ndim < 2 or residual.shape != ffn_input.shape:
        raise ValueError("residual and ffn_input must share [..., R] shape")
    if hard_mask.shape != residual.shape or st_mask.shape != residual.shape:
        raise ValueError("hard_mask and st_mask must match residual shape")
    if hard_mask.dtype != torch.bool:
        raise TypeError("hard_mask must have bool dtype")
    if not st_mask.is_floating_point():
        raise TypeError("st_mask must be floating point")
    width = residual.shape[-1]
    if width % 4:
        raise ValueError("representation width must be divisible by four")
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate_weight and up_weight must share [H, R] shape")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down_weight must have shape [R, H]")
    if any(value.device != residual.device for value in tensors):
        raise ValueError("all inputs must share a device")
    if any(value.dtype != residual.dtype for value in (ffn_input, gate_weight, up_weight, down_weight, st_mask)):
        raise ValueError("all floating inputs must share residual dtype")
    if not torch.equal(st_mask.detach(), hard_mask.to(st_mask.dtype)):
        raise ValueError("st_mask forward values must equal hard_mask")
    allowed = (0, width // 4, width // 2, 3 * width // 4)
    flat = hard_mask.reshape(-1, width)
    for row in flat:
        count = int(row.sum().item())
        if count not in allowed:
            raise ValueError("hard_mask rows must use a supported prefix capacity")
        if count and not row[:count].all().item():
            raise ValueError("hard_mask rows must be nested prefixes")


def chunked_dynamic_capacity_swiglu_residual(
    residual,
    ffn_input,
    gate_weight,
    up_weight,
    down_weight,
    hard_mask,
    st_mask,
    *,
    input_chunk_size: int,
    output_chunk_size: int | None = None,
    use_checkpoint: bool = False,
):
    """Chunk exact dynamic-capacity SwiGLU over input and output dimensions.

    Args use the same shapes as compact_st_swiglu_residual:
      residual, ffn_input, hard_mask, st_mask: [..., R]
      gate_weight/up_weight: [H, R]
      down_weight: [R, H]

    input_chunk_size bounds the input-projection GEMM width. Partial gate/up
    projections are summed before SiLU, so cross-chunk interactions are kept.
    output_chunk_size bounds each down-projection output width. The optimizer
    must still be stepped only once after the complete logical training batch.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    if not isinstance(input_chunk_size, int) or input_chunk_size <= 0:
        raise ValueError("input_chunk_size must be a positive integer")
    if output_chunk_size is None:
        output_chunk_size = input_chunk_size
    if not isinstance(output_chunk_size, int) or output_chunk_size <= 0:
        raise ValueError("output_chunk_size must be a positive integer")
    _validate(residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask)

    width = residual.shape[-1]
    flat_residual = residual.reshape(-1, width)
    flat_input = ffn_input.reshape(-1, width)
    flat_hard = hard_mask.reshape(-1, width)
    flat_st = st_mask.reshape(-1, width)
    active_counts = flat_hard.sum(dim=-1)
    output = flat_residual

    for active_width in (width // 4, width // 2, 3 * width // 4):
        rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
        if rows.numel() == 0:
            continue
        x = flat_input.index_select(0, rows)[:, :active_width]
        mask_in = flat_st.index_select(0, rows)[:, :active_width]
        x = x * mask_in

        gate = _chunked_linear_sum(
            x, gate_weight[:, :active_width], input_chunk_size,
            use_checkpoint=use_checkpoint,
        )
        up = _chunked_linear_sum(
            x, up_weight[:, :active_width], input_chunk_size,
            use_checkpoint=use_checkpoint,
        )
        hidden = F.silu(gate) * up

        down_chunks = []
        for start in range(0, width, output_chunk_size):
            stop = min(start + output_chunk_size, width)
            down_chunks.append(F.linear(hidden, down_weight[start:stop, :]))
        delta = torch.cat(down_chunks, dim=-1)
        residual_rows = flat_residual.index_select(0, rows)
        mask_out = flat_st.index_select(0, rows)
        updated_rows = residual_rows + mask_out * delta
        output = output.index_copy(0, rows, updated_rows)

    return output.reshape_as(residual)


__all__ = ["chunked_dynamic_capacity_swiglu_residual"]
