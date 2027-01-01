"""Hidden-window sparse SwiGLU with exact first-order router gradients.

The operator groups tokens by hard prefix capacity and processes the hidden
dimension in bounded windows. It recomputes each hidden window in backward,
avoiding storage of the full [tokens, hidden] activation. Forward arithmetic
is sparse in active representation width and chunked in hidden width.

The full parameter tensors and their gradients remain resident in this
reference implementation; parameter/optimizer-state paging is a separate
unimplemented stage.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc


class _HiddenWindowSparseSwiGLU(torch.autograd.Function if torch is not None else object):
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

        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_active = flat_input.index_select(0, rows)[:, :active_width]
            delta = None
            for h0 in range(0, hidden_width, hidden_chunk_size):
                h1 = min(h0 + hidden_chunk_size, hidden_width)
                gate = F.linear(x_active, gate_weight[h0:h1, :active_width])
                up = F.linear(x_active, up_weight[h0:h1, :active_width])
                hidden = F.silu(gate) * up
                partial = F.linear(hidden, down_weight[:active_width, h0:h1])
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
        grad_gate_weight = torch.zeros_like(gate_weight) if need_gate else None
        grad_up_weight = torch.zeros_like(up_weight) if need_up else None
        grad_down_weight = torch.zeros_like(down_weight) if need_down else None
        grad_probabilities = (
            torch.zeros((*hard_mask.shape[:-1], 3), dtype=ffn_input.dtype, device=ffn_input.device)
            if need_prob else None
        )
        flat_grad_input = grad_input.reshape(-1, width) if grad_input is not None else None
        flat_grad_prob = grad_probabilities.reshape(-1, 3) if grad_probabilities is not None else None

        for active_width in (width // 4, width // 2, 3 * width // 4):
            rows = (active_counts == active_width).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            x_full = flat_input.index_select(0, rows)
            grad_full = flat_grad.index_select(0, rows)
            x_active = x_full[:, :active_width]
            grad_delta = grad_full[:, :active_width]

            delta_support = (
                torch.zeros((rows.numel(), support), dtype=ffn_input.dtype, device=ffn_input.device)
                if need_prob else None
            )
            vjp_support = (
                torch.zeros_like(delta_support) if need_prob else None
            )

            for h0 in range(0, hidden_width, chunk_size):
                h1 = min(h0 + chunk_size, hidden_width)
                wg = gate_weight[h0:h1, :active_width]
                wu = up_weight[h0:h1, :active_width]
                wd = down_weight[:active_width, h0:h1]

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
                    grad_gate_weight[h0:h1, :active_width] += grad_gate.transpose(0, 1).matmul(x_active)
                if grad_up_weight is not None:
                    grad_up_weight[h0:h1, :active_width] += grad_up.transpose(0, 1).matmul(x_active)
                if grad_down_weight is not None:
                    grad_down_weight[:active_width, h0:h1] += grad_delta.transpose(0, 1).matmul(hidden)

                if need_prob:
                    delta_support += F.linear(hidden, down_weight[:support, h0:h1])
                    vjp_support += F.linear(
                        grad_gate, gate_weight[h0:h1, :support].transpose(0, 1)
                    )
                    vjp_support += F.linear(
                        grad_up, up_weight[h0:h1, :support].transpose(0, 1)
                    )
                elif flat_grad_input is not None:
                    vjp_active = F.linear(grad_gate, wg.transpose(0, 1))
                    vjp_active += F.linear(grad_up, wu.transpose(0, 1))
                    flat_grad_input[rows, :active_width] += vjp_active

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


def hidden_window_sparse_swiglu_residual(
    residual, ffn_input, gate_weight, up_weight, down_weight,
    hard_mask, probabilities, *, hidden_chunk_size: int,
):
    """Sparse prefix-capacity SwiGLU with bounded hidden activation workspace."""
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    if isinstance(hidden_chunk_size, bool) or not isinstance(hidden_chunk_size, int) or hidden_chunk_size <= 0:
        raise ValueError("hidden_chunk_size must be a positive integer")
    tensors = (residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, probabilities)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("all inputs must be torch tensors")
    if residual.ndim < 2 or residual.shape != ffn_input.shape or hard_mask.shape != residual.shape:
        raise ValueError("residual, ffn_input and hard_mask must share [..., R] shape")
    width = residual.shape[-1]
    if width % 4:
        raise ValueError("representation width must be divisible by four")
    if hard_mask.dtype != torch.bool:
        raise TypeError("hard_mask must be bool")
    if gate_weight.ndim != 2 or up_weight.shape != gate_weight.shape or gate_weight.shape[1] != width:
        raise ValueError("gate/up weights must have shape [H, R]")
    if down_weight.shape != (width, gate_weight.shape[0]):
        raise ValueError("down_weight must have shape [R, H]")
    if probabilities.shape != (*residual.shape[:-1], 3):
        raise ValueError("probabilities must have shape [..., 3]")
    if any(t.device != residual.device for t in tensors):
        raise ValueError("all tensors must share a device")
    if any(t.dtype != residual.dtype for t in (ffn_input, gate_weight, up_weight, down_weight, probabilities)):
        raise ValueError("all floating tensors must share dtype")
    if not all(torch.isfinite(t).all().item() for t in tensors):
        raise ValueError("all inputs must be finite")
    if (probabilities < 0).any().item() or not torch.allclose(
        probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0]), rtol=1e-6, atol=1e-7
    ):
        raise ValueError("probabilities must be nonnegative and sum to one")
    support = 3 * width // 4
    flat_hard = hard_mask.reshape(-1, width)
    for row in flat_hard:
        count = int(row.sum().item())
        if count not in (0, width // 4, width // 2, support):
            raise ValueError("hard_mask must use supported prefix capacities")
        if count and not row[:count].all().item():
            raise ValueError("hard_mask must use nested prefixes")
    if hard_mask[..., support:].any().item():
        raise ValueError("hard_mask exceeds the router's maximum 3/4 support")
    return _HiddenWindowSparseSwiGLU.apply(
        residual, ffn_input, gate_weight, up_weight, down_weight,
        hard_mask, probabilities, hidden_chunk_size,
    )


__all__ = ["hidden_window_sparse_swiglu_residual"]
