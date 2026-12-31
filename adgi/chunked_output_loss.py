"""Memory-bounded exact cross-entropy for dense vocabulary projections.

This experimental utility computes the same mean next-token cross-entropy as
PyTorch's dense projection + cross_entropy path, while materializing logits
for only a bounded number of positions at a time in both forward and backward.
It is intentionally not wired into the production training path yet.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight, targets, chunk_size, ignore_index):
        if hidden_states.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
            raise ValueError("expected hidden [N,D], weight [V,D], targets [N]")
        if hidden_states.shape[0] != targets.shape[0]:
            raise ValueError("hidden and target position counts must match")
        if hidden_states.shape[1] != weight.shape[1]:
            raise ValueError("hidden and output weight dimensions must match")
        if hidden_states.device != weight.device or targets.device != hidden_states.device:
            raise ValueError("hidden, weight, and targets must share a device")
        if not hidden_states.is_floating_point() or not weight.is_floating_point():
            raise TypeError("hidden and weight must use floating-point dtypes")
        autocast_enabled = torch.is_autocast_enabled(hidden_states.device.type)
        if hidden_states.dtype != weight.dtype and not autocast_enabled:
            raise TypeError(
                "hidden and weight dtypes must match outside autocast"
            )
        if targets.dtype != torch.int64:
            raise TypeError("targets must use torch.int64")
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        valid = targets != int(ignore_index)
        valid_count_tensor = valid.sum()
        invalid_target_tensor = (
            valid & ((targets < 0) | (targets >= weight.shape[0]))
        ).any()
        # Combine both scalar validations into one device-to-host transfer.
        # Separate .item()/bool conversions would synchronize CUDA twice.
        validation = torch.stack((
            valid_count_tensor,
            invalid_target_tensor.to(dtype=valid_count_tensor.dtype),
        )).tolist()
        count = int(validation[0])
        if count == 0:
            raise ValueError("targets must contain at least one non-ignored label")
        if validation[1]:
            raise ValueError("target outside output vocabulary")
        accumulation_dtype = (
            torch.float64
            if torch.float64 in (hidden_states.dtype, weight.dtype)
            else torch.float32
        )
        loss_sum = torch.zeros(
            (), device=hidden_states.device, dtype=accumulation_dtype
        )
        loss_output_dtype = hidden_states.dtype
        compute_dtype = None
        for start in range(0, targets.numel(), chunk_size):
            end = min(start + chunk_size, targets.numel())
            logits = F.linear(hidden_states[start:end], weight)
            compute_dtype = logits.dtype
            if autocast_enabled and logits.dtype in (torch.float16, torch.bfloat16):
                loss_output_dtype = torch.float32
            else:
                loss_output_dtype = hidden_states.dtype
            # Cross-entropy's low-precision kernels accumulate internally in FP32.
            # Promote chunk reductions before summing so chunk count does not add
            # another round of BF16/FP16 rounding to the scalar loss.
            stable_logits = (
                logits.float()
                if logits.dtype in (torch.float16, torch.bfloat16)
                else logits
            )
            loss_sum = loss_sum + F.cross_entropy(
                stable_logits, targets[start:end], ignore_index=int(ignore_index),
                reduction="sum",
            ).to(accumulation_dtype)
        ctx.save_for_backward(hidden_states, weight, targets)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = int(ignore_index)
        ctx.valid_count = count
        ctx.accumulation_dtype = accumulation_dtype
        ctx.compute_dtype = compute_dtype
        # Replay the forward autocast mode when recomputing logits in backward.
        # Without this, AMP forward can be followed by unintended FP32 recompute.
        ctx.autocast_device_type = hidden_states.device.type
        ctx.autocast_enabled = autocast_enabled
        ctx.autocast_dtype = torch.get_autocast_dtype(hidden_states.device.type)
        return (loss_sum / count).to(loss_output_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        hidden_states, weight, targets = ctx.saved_tensors
        accumulation_dtype = ctx.accumulation_dtype
        grad_hidden_accum = torch.zeros(
            hidden_states.shape, device=hidden_states.device,
            dtype=accumulation_dtype,
        )
        grad_weight_accum = torch.zeros(
            weight.shape, device=weight.device, dtype=accumulation_dtype
        )
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        scale = grad_output.to(accumulation_dtype) / ctx.valid_count
        # The forward projection uses one compute dtype for every chunk. Build
        # its rounded FP32/FP64 backward operand once, not once per chunk.
        # This preserves the exact accumulation path while avoiding repeated
        # full [V,D] casts and allocator churn in the backward loop.
        weight_compute = weight.to(ctx.compute_dtype).to(accumulation_dtype)
        with torch.autocast(
            device_type=ctx.autocast_device_type,
            dtype=ctx.autocast_dtype,
            enabled=ctx.autocast_enabled,
        ):
            for start in range(0, targets.numel(), chunk_size):
                end = min(start + chunk_size, targets.numel())
                hidden = hidden_states[start:end]
                target = targets[start:end]
                logits = F.linear(hidden, weight)
                # Accumulate matrix-product gradients in FP32 (FP64 for FP64
                # inputs). Quantize operands to the forward projection dtype
                # first, matching autocast's rounded forward operands.
                probabilities = torch.softmax(
                    logits.to(accumulation_dtype), dim=-1
                )
                valid = target != ignore_index
                # Advanced indexing with an empty selection is valid, so avoid
                # a tensor-to-host boolean branch here. On CUDA, valid.any()
                # would synchronize the device once per chunk.
                rows = torch.arange(end - start, device=target.device)[valid]
                probabilities[rows, target[valid]] -= 1
                probabilities[~valid] = 0
                probabilities.mul_(scale)
                hidden_compute = hidden.to(logits.dtype).to(accumulation_dtype)
                grad_hidden_accum[start:end] = probabilities @ weight_compute
                grad_weight_accum.add_(
                    probabilities.transpose(0, 1) @ hidden_compute
                )
        grad_hidden = grad_hidden_accum.to(hidden_states.dtype)
        grad_weight = grad_weight_accum.to(weight.dtype)
        return grad_hidden, grad_weight, None, None, None


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Return mean CE without retaining a full [positions, vocabulary] tensor."""
    return _ChunkedLinearCrossEntropy.apply(
        hidden_states, weight, targets, chunk_size, ignore_index
    )
