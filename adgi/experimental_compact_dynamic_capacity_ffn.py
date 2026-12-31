"""Compact hard-forward dynamic-capacity SwiGLU with ST-surrogate backward.

The forward pass gathers active coordinates and performs compact projections.
The backward pass recomputes the dense ST reference equation to provide the
same router surrogate gradient as the dense mechanics path. Therefore this
prototype proves compact forward semantics only; it does NOT claim end-to-end
training FLOP savings because backward remains dense.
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
        ctx.save_for_backward(residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask)
        width = residual.shape[-1]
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
        higher_order = torch.is_grad_enabled()
        residual, ffn_input, gate_weight, up_weight, down_weight, hard_mask, st_mask = ctx.saved_tensors
        if not torch.is_grad_enabled():
            # Re-enable autograd explicitly: the custom backward uses a
            # differentiable dense surrogate to obtain the exact ST VJP.
            pass
        with torch.enable_grad():
            r = residual.detach().requires_grad_(True)
            x = ffn_input.detach().requires_grad_(True)
            gw = gate_weight.detach().requires_grad_(True)
            uw = up_weight.detach().requires_grad_(True)
            dw = down_weight.detach().requires_grad_(True)
            mask = st_mask.detach().requires_grad_(True)
            # st_mask's forward values are hard binary values; its upstream
            # graph carries the soft router surrogate gradient.
            gate = F.linear(x * mask, gw)
            up = F.linear(x * mask, uw)
            hidden = F.silu(gate) * up
            delta = F.linear(hidden, dw)
            dense_surrogate = r + mask * delta
            grads = torch.autograd.grad(
                dense_surrogate,
                (r, x, gw, uw, dw, mask),
                grad_output,
                allow_unused=False,
                create_graph=higher_order,
            )
        return (*grads[:5], None, grads[5])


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
