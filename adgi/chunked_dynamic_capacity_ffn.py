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
    """Exact dense-equivalent chunked SwiGLU for straight-through masks.

    All logical input coordinates participate in the projection loop, even
    when their hard forward mask is zero. This is required because the
    straight-through estimator must retain gradients for currently inactive
    coordinates so that capacity can grow. Chunking bounds projection
    workspace without changing that gradient contract.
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
    # Do not slice to the active hard prefix: doing so would silently erase
    # dL/d(st_mask) for inactive coordinates and prevent the router from
    # learning to expand capacity. Forward values remain exactly hard-masked.
    masked_input = ffn_input.reshape(-1, width) * st_mask.reshape(-1, width)
    gate = _chunked_linear_sum(
        masked_input, gate_weight, input_chunk_size,
        use_checkpoint=use_checkpoint,
    )
    up = _chunked_linear_sum(
        masked_input, up_weight, input_chunk_size,
        use_checkpoint=use_checkpoint,
    )
    hidden = F.silu(gate) * up

    down_chunks = []
    for start in range(0, width, output_chunk_size):
        stop = min(start + output_chunk_size, width)
        down_chunks.append(F.linear(hidden, down_weight[start:stop, :]))
    delta = torch.cat(down_chunks, dim=-1).reshape_as(residual)
    return residual + st_mask * delta


__all__ = ["chunked_dynamic_capacity_swiglu_residual"]
