"""Compact hard-forward dynamic-capacity SwiGLU with exact first-order ST VJP.

Forward and FFN parameter gradients use active coordinates. For a learned
three-level prefix router, the exact mask VJP is computed over its maximum
3R/4 support; coordinates beyond that support have identically zero mask
derivative. This remains a Python correctness reference, not a fused kernel
or an end-to-end training speedup claim.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc


class _CompactSTSwiGLU(torch.autograd.Function if torch is not None else object):
    @staticmethod
    def forward(ctx, residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask):
        width = residual.shape[-1]
        if st_mask.requires_grad:
            if width % 4:
                raise ValueError("router-gradient mode requires representation width divisible by four")
            router_support_width = 3 * width // 4
            if hard_mask[..., router_support_width:].any().item():
                raise ValueError("hard_mask exceeds the router's maximum 3/4-capacity support")
        else:
            router_support_width = 0
        ctx.router_support_width = router_support_width
        ctx.save_for_backward(residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask)
        flat_residual = residual.reshape(-1, width)
        flat_input = ffn_input.reshape(-1, width)
        flat_mask = hard_mask.reshape(-1, width)
        rows = []
        for row_index in range(flat_residual.shape[0]):
            row = flat_residual[row_index]
            active_idx = flat_mask[row_index].nonzero(as_tuple=False).flatten()
            if active_idx.numel() == 0:
                rows.append(row)
                continue
            selected_input = flat_input[row_index].index_select(0, active_idx).unsqueeze(0)
            gate = F.linear(selected_input, gate_weight.index_select(1, active_idx))
            up = F.linear(selected_input, up_weight.index_select(1, active_idx))
            hidden = F.silu(gate) * up
            delta = F.linear(hidden, down_weight.index_select(0, active_idx)).squeeze(0)
            rows.append(row.index_add(0, active_idx, delta))
        return torch.stack(rows, dim=0).reshape_as(residual)

    @staticmethod
    def backward(ctx, grad_output):
        residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask = ctx.saved_tensors
        width = residual.shape[-1]
        flat_input = ffn_input.reshape(-1, width)
        flat_grad = grad_output.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)

        grad_input_rows = []
        grad_mask_rows = []
        grad_gate_weight = torch.zeros_like(gate_weight) if ctx.needs_input_grad[2] else None
        grad_up_weight = torch.zeros_like(up_weight) if ctx.needs_input_grad[3] else None
        grad_down_weight = torch.zeros_like(down_weight) if ctx.needs_input_grad[4] else None
        need_router_vjp = ctx.needs_input_grad[6]

        for row_index in range(flat_input.shape[0]):
            x_row = flat_input[row_index]
            grad_row = flat_grad[row_index]
            active_idx = flat_hard[row_index].nonzero(as_tuple=False).flatten()
            if active_idx.numel() == 0:
                if ctx.needs_input_grad[1]:
                    grad_input_rows.append(torch.zeros_like(x_row))
                if need_router_vjp:
                    grad_mask_rows.append(torch.zeros_like(x_row))
                continue

            x_active = x_row.index_select(0, active_idx)
            gate_active_weight = gate_weight.index_select(1, active_idx)
            up_active_weight = up_weight.index_select(1, active_idx)
            down_active_weight = down_weight.index_select(0, active_idx)

            gate = F.linear(x_active.unsqueeze(0), gate_active_weight).squeeze(0)
            up = F.linear(x_active.unsqueeze(0), up_active_weight).squeeze(0)
            silu_gate = F.silu(gate)
            hidden = silu_gate * up

            grad_delta_active = grad_row.index_select(0, active_idx)
            grad_hidden = down_active_weight.transpose(0, 1).matmul(grad_delta_active)
            sigmoid_gate = torch.sigmoid(gate)
            silu_derivative = sigmoid_gate * (1.0 + gate * (1.0 - sigmoid_gate))
            grad_gate = grad_hidden * up * silu_derivative
            grad_up = grad_hidden * silu_gate

            if grad_gate_weight is not None:
                contribution = grad_gate.unsqueeze(1) * x_active.unsqueeze(0)
                grad_gate_weight = grad_gate_weight.index_add(1, active_idx, contribution)
            if grad_up_weight is not None:
                contribution = grad_up.unsqueeze(1) * x_active.unsqueeze(0)
                grad_up_weight = grad_up_weight.index_add(1, active_idx, contribution)
            if grad_down_weight is not None:
                contribution = grad_delta_active.unsqueeze(1) * hidden.unsqueeze(0)
                grad_down_weight = grad_down_weight.index_add(0, active_idx, contribution)

            if need_router_vjp:
                # The router has only three nested-prefix levels up to 3R/4.
                # Coordinates beyond that support have identically zero soft
                # mask and therefore identically zero ST mask gradient.
                support = ctx.router_support_width
                delta_support = down_weight[:support, :].matmul(hidden)
                vjp_support = gate_weight[:, :support].transpose(0, 1).matmul(grad_gate)
                vjp_support = vjp_support + up_weight[:, :support].transpose(0, 1).matmul(grad_up)
                support_grad = grad_row[:support] * delta_support + x_row[:support] * vjp_support
                grad_mask_rows.append(torch.cat((support_grad, torch.zeros_like(x_row[support:])), dim=0))
                if ctx.needs_input_grad[1]:
                    grad_input_rows.append(torch.zeros_like(x_row).index_copy(
                        0, active_idx, vjp_support.index_select(0, active_idx)
                    ))
            elif ctx.needs_input_grad[1]:
                vjp_active = gate_active_weight.transpose(0, 1).matmul(grad_gate)
                vjp_active = vjp_active + up_active_weight.transpose(0, 1).matmul(grad_up)
                grad_input_rows.append(torch.zeros_like(x_row).index_copy(0, active_idx, vjp_active))

        grad_input = None
        if ctx.needs_input_grad[1]:
            grad_input = torch.stack(grad_input_rows, dim=0).reshape_as(ffn_input)
        grad_mask = None
        if need_router_vjp:
            grad_mask = torch.stack(grad_mask_rows, dim=0).reshape_as(st_mask)

        return (
            grad_output if ctx.needs_input_grad[0] else None,
            grad_input,
            grad_gate_weight,
            grad_up_weight,
            grad_down_weight,
            None,
            grad_mask,
        )


def compact_st_swiglu_residual(residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask):
    """Apply compact active-coordinate forward with dense-equivalent ST gradients.

    Shapes:
      residual, ffn_input, hard_mask, st_mask: [..., R]
      gate_weight/up_weight: [H, R]
      down_weight: [R, H]

    hard_mask is bool and determines the actual gathered coordinates.
    st_mask must have exactly the same hard forward values and carries the
    router's soft backward graph. Inactive residual coordinates are untouched.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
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
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate_weight and up_weight must share [H, R] shape")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down_weight must have shape [R, H]")
    if any(value.device != residual.device for value in tensors):
        raise ValueError("all inputs must share a device")
    if any(value.dtype != residual.dtype for value in (ffn_input, gate_weight, up_weight, down_weight, st_mask)):
        raise ValueError("all floating inputs must share residual dtype")
    if not all(torch.isfinite(value).all().item() for value in (residual, ffn_input, gate_weight, up_weight, down_weight, st_mask)):
        raise ValueError("all floating inputs must be finite")
    if not torch.equal(st_mask.detach(), hard_mask.to(st_mask.dtype)):
        raise ValueError("st_mask forward values must equal hard_mask")
    return _CompactSTSwiGLU.apply(
        residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask
    )


class _CompactProbabilitySwiGLU(torch.autograd.Function):
    """Grouped compact FFN with direct exact VJP to three router probabilities."""

    @staticmethod
    def forward(ctx, residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities):
        width = residual.shape[-1]
        if probabilities.requires_grad:
            if width % 4:
                raise ValueError("router-gradient mode requires representation width divisible by four")
            support = 3 * width // 4
            if hard_mask[..., support:].any().item():
                raise ValueError("hard_mask exceeds the router's maximum 3/4-capacity support")
            if probabilities.shape != (*residual.shape[:-1], 3):
                raise ValueError("probabilities must have shape [..., 3]")
            if not torch.isfinite(probabilities).all().item() or (probabilities < 0).any().item():
                raise ValueError("router probabilities must be finite and nonnegative")
            if not torch.allclose(probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0]), rtol=1e-6, atol=1e-7):
                raise ValueError("router probabilities must sum to one")
        else:
            support = 0
        _validate_prefix_capacity_mask(hard_mask, width)
        ctx.router_support_width = support
        ctx.save_for_backward(ffn_input, gate_weight, up_weight, down_weight, hard_mask)

        flat_residual = residual.reshape(-1, width)
        flat_input = ffn_input.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)
        active_counts = flat_hard.sum(dim=-1)
        flat_output = flat_residual.clone()
        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_active = flat_input.index_select(0, rows)[:, :active_width]
            gate = F.linear(x_active, gate_weight[:, :active_width])
            up = F.linear(x_active, up_weight[:, :active_width])
            hidden = F.silu(gate) * up
            delta = F.linear(hidden, down_weight[:active_width, :])
            flat_output[rows, :active_width] += delta
        return flat_output.reshape_as(residual)

    @staticmethod
    def backward(ctx, grad_output):
        ffn_input, gate_weight, up_weight, down_weight, hard_mask = ctx.saved_tensors
        width = ffn_input.shape[-1]
        flat_input = ffn_input.reshape(-1, width)
        flat_grad = grad_output.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)
        active_counts = flat_hard.sum(dim=-1)
        support = ctx.router_support_width
        need_prob_vjp = ctx.needs_input_grad[6]

        grad_input = torch.zeros_like(ffn_input) if ctx.needs_input_grad[1] else None
        flat_grad_input = grad_input.reshape(-1, width) if grad_input is not None else None
        grad_probabilities = (
            torch.zeros((*hard_mask.shape[:-1], 3), dtype=ffn_input.dtype, device=ffn_input.device)
            if need_prob_vjp else None
        )
        flat_grad_probabilities = (
            grad_probabilities.reshape(-1, 3) if grad_probabilities is not None else None
        )
        grad_gate_weight = torch.zeros_like(gate_weight) if ctx.needs_input_grad[2] else None
        grad_up_weight = torch.zeros_like(up_weight) if ctx.needs_input_grad[3] else None
        grad_down_weight = torch.zeros_like(down_weight) if ctx.needs_input_grad[4] else None

        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_full = flat_input.index_select(0, rows)
            grad_full = flat_grad.index_select(0, rows)
            x_active = x_full[:, :active_width]
            grad_delta_active = grad_full[:, :active_width]

            gate_active_weight = gate_weight[:, :active_width]
            up_active_weight = up_weight[:, :active_width]
            down_active_weight = down_weight[:active_width, :]
            gate = F.linear(x_active, gate_active_weight)
            up = F.linear(x_active, up_active_weight)
            silu_gate = F.silu(gate)
            hidden = silu_gate * up

            grad_hidden = grad_delta_active.matmul(down_active_weight)
            sigmoid_gate = torch.sigmoid(gate)
            silu_derivative = sigmoid_gate * (1.0 + gate * (1.0 - sigmoid_gate))
            grad_gate = grad_hidden * up * silu_derivative
            grad_up = grad_hidden * silu_gate

            if grad_gate_weight is not None:
                grad_gate_weight[:, :active_width] += grad_gate.transpose(0, 1).matmul(x_active)
            if grad_up_weight is not None:
                grad_up_weight[:, :active_width] += grad_up.transpose(0, 1).matmul(x_active)
            if grad_down_weight is not None:
                grad_down_weight[:active_width, :] += grad_delta_active.transpose(0, 1).matmul(hidden)

            if need_prob_vjp:
                chunk_width = width // 4
                chunk_sums = []
                for chunk_index in range(3):
                    start = chunk_index * chunk_width
                    end = start + chunk_width
                    delta_chunk = F.linear(hidden, down_weight[start:end, :])
                    vjp_chunk = F.linear(grad_gate, gate_weight[:, start:end].transpose(0, 1))
                    vjp_chunk = vjp_chunk + F.linear(grad_up, up_weight[:, start:end].transpose(0, 1))
                    contribution = (
                        grad_full[:, start:end] * delta_chunk
                        + x_full[:, start:end] * vjp_chunk
                    ).sum(dim=-1)
                    chunk_sums.append(contribution)
                    if flat_grad_input is not None and end <= active_width:
                        flat_grad_input[rows, start:end] = vjp_chunk
                c0, c1, c2 = chunk_sums
                flat_grad_probabilities[rows, 0] = c0
                flat_grad_probabilities[rows, 1] = c0 + c1
                flat_grad_probabilities[rows, 2] = c0 + c1 + c2
            elif flat_grad_input is not None:
                vjp_active = F.linear(grad_gate, gate_active_weight.transpose(0, 1))
                vjp_active = vjp_active + F.linear(grad_up, up_active_weight.transpose(0, 1))
                flat_grad_input[rows, :active_width] = vjp_active

        return (
            grad_output if ctx.needs_input_grad[0] else None,
            grad_input,
            grad_gate_weight,
            grad_up_weight,
            grad_down_weight,
            None,
            grad_probabilities,
        )


def _validate_prefix_capacity_mask(hard_mask, width):
    """Require each row to be one of the router's nested-prefix capacities."""
    flat = hard_mask.reshape(-1, width)
    allowed = (0, width // 4, width // 2, 3 * width // 4)
    if width % 4:
        raise ValueError("representation width must be divisible by four")
    for row in flat:
        active_count = int(row.sum().item())
        if active_count not in allowed:
            raise ValueError("hard_mask rows must use a supported prefix capacity")
        if active_count and not row[:active_count].all().item():
            raise ValueError("hard_mask rows must be nested prefixes")


def compact_router_st_swiglu_residual(
    residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities
):
    """Compact FFN whose exact router VJP is returned directly to [..,3] probabilities.

    Unlike `compact_st_swiglu_residual`, this avoids creating a full-width
    per-coordinate ST-mask gradient tensor. Probabilities must be the same
    softmax probabilities used to construct the router's nested-prefix soft
    mask; hard_mask supplies the discrete forward assignment.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    tensors = (residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all inputs must be torch tensors")
    if residual.ndim < 2 or residual.shape != ffn_input.shape or hard_mask.shape != residual.shape:
        raise ValueError("residual, ffn_input, and hard_mask must share [..., R] shape")
    if hard_mask.dtype != torch.bool:
        raise TypeError("hard_mask must have bool dtype")
    width = residual.shape[-1]
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate_weight and up_weight must share [H, R] shape")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down_weight must have shape [R, H]")
    if probabilities.shape != (*residual.shape[:-1], 3) or not probabilities.is_floating_point():
        raise ValueError("probabilities must be floating point with shape [..., 3]")
    if any(value.device != residual.device for value in tensors):
        raise ValueError("all inputs must share a device")
    if any(value.dtype != residual.dtype for value in (ffn_input, gate_weight, up_weight, down_weight, probabilities)):
        raise ValueError("all floating inputs must share residual dtype")
    if not all(torch.isfinite(value).all().item() for value in (residual, ffn_input, gate_weight, up_weight, down_weight, probabilities)):
        raise ValueError("all floating inputs must be finite")
    if (probabilities < 0).any().item() or not torch.allclose(
        probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0]), rtol=1e-6, atol=1e-7
    ):
        raise ValueError("router probabilities must be nonnegative and sum to one")
    return _CompactProbabilitySwiGLU.apply(
        residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities
    )


class _GroupedCoordinateSwiGLU(torch.autograd.Function):
    """Grouped compact FFN returning the full coordinate-mask VJP."""

    @staticmethod
    def forward(ctx, residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask):
        width = residual.shape[-1]
        if st_mask.requires_grad:
            if width % 4:
                raise ValueError("router-gradient mode requires representation width divisible by four")
            support = 3 * width // 4
            if hard_mask[..., support:].any().item():
                raise ValueError("hard_mask exceeds the router's maximum 3/4-capacity support")
        else:
            support = 0
        _validate_prefix_capacity_mask(hard_mask, width)
        if not torch.equal(st_mask.detach(), hard_mask.to(st_mask.dtype)):
            raise ValueError("st_mask forward values must equal hard_mask")
        ctx.router_support_width = support
        ctx.save_for_backward(ffn_input, gate_weight, up_weight, down_weight, hard_mask)

        flat_residual = residual.reshape(-1, width)
        flat_input = ffn_input.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)
        active_counts = flat_hard.sum(dim=-1)
        flat_output = flat_residual.clone()
        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_active = flat_input.index_select(0, rows)[:, :active_width]
            gate = F.linear(x_active, gate_weight[:, :active_width])
            up = F.linear(x_active, up_weight[:, :active_width])
            hidden = F.silu(gate) * up
            delta = F.linear(hidden, down_weight[:active_width, :])
            flat_output[rows, :active_width] += delta
        return flat_output.reshape_as(residual)

    @staticmethod
    def backward(ctx, grad_output):
        ffn_input, gate_weight, up_weight, down_weight, hard_mask = ctx.saved_tensors
        width = ffn_input.shape[-1]
        flat_input = ffn_input.reshape(-1, width)
        flat_grad = grad_output.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)
        active_counts = flat_hard.sum(dim=-1)
        support = ctx.router_support_width
        need_mask_vjp = ctx.needs_input_grad[6]

        grad_input = torch.zeros_like(ffn_input) if ctx.needs_input_grad[1] else None
        flat_grad_input = grad_input.reshape(-1, width) if grad_input is not None else None
        grad_mask = (
            torch.zeros_like(hard_mask, dtype=ffn_input.dtype) if need_mask_vjp else None
        )
        flat_grad_mask = grad_mask.reshape(-1, width) if grad_mask is not None else None
        grad_gate_weight = torch.zeros_like(gate_weight) if ctx.needs_input_grad[2] else None
        grad_up_weight = torch.zeros_like(up_weight) if ctx.needs_input_grad[3] else None
        grad_down_weight = torch.zeros_like(down_weight) if ctx.needs_input_grad[4] else None

        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_full = flat_input.index_select(0, rows)
            grad_full = flat_grad.index_select(0, rows)
            x_active = x_full[:, :active_width]
            grad_delta_active = grad_full[:, :active_width]
            gate_active_weight = gate_weight[:, :active_width]
            up_active_weight = up_weight[:, :active_width]
            down_active_weight = down_weight[:active_width, :]

            gate = F.linear(x_active, gate_active_weight)
            up = F.linear(x_active, up_active_weight)
            silu_gate = F.silu(gate)
            hidden = silu_gate * up
            grad_hidden = grad_delta_active.matmul(down_active_weight)
            sigmoid_gate = torch.sigmoid(gate)
            silu_derivative = sigmoid_gate * (1.0 + gate * (1.0 - sigmoid_gate))
            grad_gate = grad_hidden * up * silu_derivative
            grad_up = grad_hidden * silu_gate

            if grad_gate_weight is not None:
                grad_gate_weight[:, :active_width] += grad_gate.transpose(0, 1).matmul(x_active)
            if grad_up_weight is not None:
                grad_up_weight[:, :active_width] += grad_up.transpose(0, 1).matmul(x_active)
            if grad_down_weight is not None:
                grad_down_weight[:active_width, :] += grad_delta_active.transpose(0, 1).matmul(hidden)

            if need_mask_vjp:
                delta_support = F.linear(hidden, down_weight[:support, :])
                vjp_support = F.linear(grad_gate, gate_weight[:, :support].transpose(0, 1))
                vjp_support = vjp_support + F.linear(grad_up, up_weight[:, :support].transpose(0, 1))
                flat_grad_mask[rows, :support] = (
                    grad_full[:, :support] * delta_support
                    + x_full[:, :support] * vjp_support
                )
                if flat_grad_input is not None:
                    flat_grad_input[rows, :active_width] = vjp_support[:, :active_width]
            elif flat_grad_input is not None:
                vjp_active = F.linear(grad_gate, gate_active_weight.transpose(0, 1))
                vjp_active = vjp_active + F.linear(grad_up, up_active_weight.transpose(0, 1))
                flat_grad_input[rows, :active_width] = vjp_active

        return (
            grad_output if ctx.needs_input_grad[0] else None,
            grad_input,
            grad_gate_weight,
            grad_up_weight,
            grad_down_weight,
            None,
            grad_mask,
        )


def compact_grouped_coordinate_vjp_swiglu_residual(
    residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask
):
    """Grouped compact FFN with a full coordinate-mask gradient output.

    This is the matched control for `compact_router_st_swiglu_residual`: both
    use the same capacity-grouped batched forward/backward projections, while
    this path materializes the [..., R] mask VJP and lets the router reduce it
    to three probabilities through its ordinary soft-mask graph.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    tensors = (residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all inputs must be torch tensors")
    if residual.ndim < 2 or residual.shape != ffn_input.shape or hard_mask.shape != residual.shape or st_mask.shape != residual.shape:
        raise ValueError("residual, ffn_input, hard_mask, and st_mask must share [..., R] shape")
    if hard_mask.dtype != torch.bool:
        raise TypeError("hard_mask must have bool dtype")
    if not st_mask.is_floating_point():
        raise TypeError("st_mask must be floating point")
    width = residual.shape[-1]
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate_weight and up_weight must have [H, R] shape")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down_weight must have [R, H] shape")
    if any(value.device != residual.device for value in tensors):
        raise ValueError("all inputs must share a device")
    if any(value.dtype != residual.dtype for value in (ffn_input, gate_weight, up_weight, down_weight, st_mask)):
        raise ValueError("all floating inputs must share residual dtype")
    if not all(torch.isfinite(value).all().item() for value in (residual, ffn_input, gate_weight, up_weight, down_weight, st_mask)):
        raise ValueError("all floating inputs must be finite")
    return _GroupedCoordinateSwiGLU.apply(
        residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask
    )
