"""CPU-master, hidden-window-paged sparse dynamic-capacity SwiGLU.

The three FFN weight matrices remain CPU-resident. Forward copies only one
hidden window and the active representation prefix to the compute device.
Backward recomputes that window, accumulates input/router VJPs on the compute
device, and writes each parameter-gradient window back to CPU. Consequently
FFN parameter gradients and optimizer moments need not occupy GPU memory.

This is a correctness-first paging reference. It does not yet overlap transfers,
use a double buffer, or establish a GPU speedup. CPU master weights and their
optimizer states require sufficient host RAM.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc


class _CPUPagedSparseSwiGLU(torch.autograd.Function if torch is not None else object):
    @staticmethod
    def forward(ctx, residual, ffn_input, gate_weight, up_weight, down_weight,
                hard_mask, probabilities, hidden_chunk_size):
        width = residual.shape[-1]
        hidden_width = gate_weight.shape[0]
        support = 3 * width // 4 if probabilities.requires_grad else 0
        ctx.hidden_chunk_size = hidden_chunk_size
        ctx.router_support = support
        ctx.save_for_backward(ffn_input, gate_weight, up_weight, down_weight, hard_mask)

        flat_residual = residual.reshape(-1, width)
        flat_input = ffn_input.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)
        active_counts = flat_hard.sum(dim=-1)
        output = flat_residual.clone()
        device = ffn_input.device

        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_active = flat_input.index_select(0, rows)[:, :active_width]
            delta = None
            for h0 in range(0, hidden_width, hidden_chunk_size):
                h1 = min(h0 + hidden_chunk_size, hidden_width)
                wg = gate_weight[h0:h1, :active_width].to(device=device, non_blocking=gate_weight.is_pinned())
                wu = up_weight[h0:h1, :active_width].to(device=device, non_blocking=up_weight.is_pinned())
                wd = down_weight[:active_width, h0:h1].to(device=device, non_blocking=down_weight.is_pinned())
                gate = F.linear(x_active, wg)
                up = F.linear(x_active, wu)
                hidden = F.silu(gate) * up
                partial = F.linear(hidden, wd)
                delta = partial if delta is None else delta + partial
            output[rows, :active_width] += delta
        return output.reshape_as(residual)

    @staticmethod
    def backward(ctx, grad_output):
        ffn_input, gate_weight, up_weight, down_weight, hard_mask = ctx.saved_tensors
        width = ffn_input.shape[-1]
        hidden_width = gate_weight.shape[0]
        chunk_size = ctx.hidden_chunk_size
        support = ctx.router_support
        device = ffn_input.device

        flat_input = ffn_input.reshape(-1, width)
        flat_grad = grad_output.reshape(-1, width)
        flat_hard = hard_mask.reshape(-1, width)
        active_counts = flat_hard.sum(dim=-1)

        need_input = ctx.needs_input_grad[1]
        need_gate = ctx.needs_input_grad[2]
        need_up = ctx.needs_input_grad[3]
        need_down = ctx.needs_input_grad[4]
        need_prob = ctx.needs_input_grad[6]

        grad_input = torch.zeros_like(ffn_input) if need_input else None
        flat_grad_input = grad_input.reshape(-1, width) if grad_input is not None else None
        grad_gate_weight = torch.zeros_like(gate_weight, device="cpu") if need_gate else None
        grad_up_weight = torch.zeros_like(up_weight, device="cpu") if need_up else None
        grad_down_weight = torch.zeros_like(down_weight, device="cpu") if need_down else None
        grad_probabilities = (
            torch.zeros((*hard_mask.shape[:-1], 3), dtype=ffn_input.dtype, device=device)
            if need_prob else None
        )
        flat_grad_prob = grad_probabilities.reshape(-1, 3) if grad_probabilities is not None else None

        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_full = flat_input.index_select(0, rows)
            grad_full = flat_grad.index_select(0, rows)
            x_active = x_full[:, :active_width]
            grad_delta = grad_full[:, :active_width]

            delta_support = torch.zeros((rows.numel(), support), dtype=ffn_input.dtype, device=device) if need_prob else None
            vjp_support = torch.zeros_like(delta_support) if need_prob else None
            vjp_active = torch.zeros_like(x_active) if (need_input and not need_prob) else None

            for h0 in range(0, hidden_width, chunk_size):
                h1 = min(h0 + chunk_size, hidden_width)
                wg_cpu = gate_weight[h0:h1, :active_width]
                wu_cpu = up_weight[h0:h1, :active_width]
                wd_cpu = down_weight[:active_width, h0:h1]
                wg = wg_cpu.to(device=device, non_blocking=gate_weight.is_pinned())
                wu = wu_cpu.to(device=device, non_blocking=up_weight.is_pinned())
                wd = wd_cpu.to(device=device, non_blocking=down_weight.is_pinned())

                gate = F.linear(x_active, wg)
                up = F.linear(x_active, wu)
                silu_gate = F.silu(gate)
                hidden = silu_gate * up
                grad_hidden = grad_delta.matmul(wd)
                sigmoid_gate = torch.sigmoid(gate)
                silu_derivative = sigmoid_gate * (1.0 + gate * (1.0 - sigmoid_gate))
                grad_gate = grad_hidden * up * silu_derivative
                grad_up = grad_hidden * silu_gate

                if grad_gate_weight is not None:
                    grad_gate_weight[h0:h1, :active_width] += (
                        grad_gate.transpose(0, 1).matmul(x_active).to(device="cpu")
                    )
                if grad_up_weight is not None:
                    grad_up_weight[h0:h1, :active_width] += (
                        grad_up.transpose(0, 1).matmul(x_active).to(device="cpu")
                    )
                if grad_down_weight is not None:
                    grad_down_weight[:active_width, h0:h1] += (
                        grad_delta.transpose(0, 1).matmul(hidden).to(device="cpu")
                    )

                if need_prob:
                    down_support = down_weight[:support, h0:h1].to(
                        device=device, non_blocking=down_weight.is_pinned()
                    )
                    gate_support = gate_weight[h0:h1, :support].to(
                        device=device, non_blocking=gate_weight.is_pinned()
                    )
                    up_support = up_weight[h0:h1, :support].to(
                        device=device, non_blocking=up_weight.is_pinned()
                    )
                    delta_support += F.linear(hidden, down_support)
                    vjp_support += F.linear(grad_gate, gate_support.transpose(0, 1))
                    vjp_support += F.linear(grad_up, up_support.transpose(0, 1))
                elif vjp_active is not None:
                    vjp_active += F.linear(grad_gate, wg.transpose(0, 1))
                    vjp_active += F.linear(grad_up, wu.transpose(0, 1))

            if need_prob:
                contribution = (
                    grad_full[:, :support] * delta_support
                    + x_full[:, :support] * vjp_support
                )
                quarter = width // 4
                sums = contribution.reshape(-1, 3, quarter).sum(dim=-1)
                c0, c1, c2 = sums.unbind(dim=-1)
                flat_grad_prob[rows, 0] = c0
                flat_grad_prob[rows, 1] = c0 + c1
                flat_grad_prob[rows, 2] = c0 + c1 + c2
                if flat_grad_input is not None:
                    flat_grad_input[rows, :active_width] = vjp_support[:, :active_width]
            elif flat_grad_input is not None:
                flat_grad_input[rows, :active_width] = vjp_active

        return (
            grad_output if ctx.needs_input_grad[0] else None,
            grad_input,
            grad_gate_weight,
            grad_up_weight,
            grad_down_weight,
            None,
            grad_probabilities,
            None,
        )


def cpu_paged_dynamic_capacity_swiglu_residual(
    residual, ffn_input, gate_weight, up_weight, down_weight,
    hard_mask, probabilities, *, hidden_chunk_size: int = 128,
):
    """Run sparse FFN with CPU master weights and CPU-resident weight gradients."""
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    if isinstance(hidden_chunk_size, bool) or not isinstance(hidden_chunk_size, int) or hidden_chunk_size <= 0:
        raise ValueError("hidden_chunk_size must be a positive integer")
    tensors = (residual, ffn_input, hard_mask, probabilities)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("compute inputs must be torch tensors")
    if not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in (gate_weight, up_weight, down_weight)):
        raise ValueError("gate/up/down master weights must remain on CPU")
    width = residual.shape[-1]
    if residual.ndim < 2 or residual.shape != ffn_input.shape or hard_mask.shape != residual.shape:
        raise ValueError("residual, input and hard mask must share [..., R] shape")
    if width % 4 or hard_mask.dtype != torch.bool:
        raise ValueError("representation width must be divisible by four and hard mask bool")
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate/up weights must have shape [H, R]")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down weight must have shape [R, H]")
    if probabilities.shape != (*residual.shape[:-1], 3):
        raise ValueError("probabilities must have shape [..., 3]")
    if any(t.device != residual.device for t in tensors):
        raise ValueError("residual, input, hard mask and probabilities must share compute device")
    if any(t.dtype != residual.dtype for t in (ffn_input, probabilities, gate_weight, up_weight, down_weight)):
        raise ValueError("all floating tensors must share dtype")
    if any(t.requires_grad is False for t in (gate_weight, up_weight, down_weight)):
        raise ValueError("CPU master weights must require gradients")
    if not torch.isfinite(probabilities).all().item() or (probabilities < 0).any().item():
        raise ValueError("probabilities must be finite and nonnegative")
    if not torch.allclose(probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0]), rtol=1e-6, atol=1e-7):
        raise ValueError("probabilities must sum to one")
    support = 3 * width // 4
    for row in hard_mask.reshape(-1, width):
        count = int(row.sum().item())
        if count not in (0, width // 4, width // 2, support):
            raise ValueError("hard mask must use supported prefix capacities")
        if count and not row[:count].all().item():
            raise ValueError("hard mask must use nested prefixes")
    if hard_mask[..., support:].any().item():
        raise ValueError("hard mask exceeds router's maximum 3/4 support")
    return _CPUPagedSparseSwiGLU.apply(
        residual, ffn_input, gate_weight, up_weight, down_weight,
        hard_mask, probabilities, hidden_chunk_size,
    )


__all__ = ["cpu_paged_dynamic_capacity_swiglu_residual"]
