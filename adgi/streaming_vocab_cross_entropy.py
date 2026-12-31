"""Exact streaming-vocabulary cross entropy research prototype.

Computes the full-vocabulary log-normalizer with online logaddexp over
vocabulary tiles. It never materializes a [positions, full_vocab] logits or
probability tensor. This first version intentionally requires matching input
dtypes and does not support autocast; it is isolated from the production path.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class _StreamingVocabCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, position_chunk, vocab_chunk, ignore_index):
        if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
            raise ValueError("expected hidden [N,D], weight [V,D], targets [N]")
        if hidden.shape[0] != targets.numel() or hidden.shape[1] != weight.shape[1]:
            raise ValueError("incompatible hidden, weight, and target shapes")
        if torch.is_autocast_enabled(hidden.device.type):
            raise TypeError("autocast is not supported by this research prototype")
        if hidden.device != weight.device or targets.device != hidden.device:
            raise ValueError("hidden, weight, and targets must share a device")
        if not hidden.is_floating_point() or hidden.dtype != weight.dtype:
            raise TypeError("hidden and weight must share a floating-point dtype")
        if targets.dtype != torch.int64:
            raise TypeError("targets must use torch.int64")
        if position_chunk <= 0 or vocab_chunk <= 0:
            raise ValueError("chunk sizes must be positive")
        valid = targets != ignore_index
        count = int(valid.sum().item())
        if count == 0:
            raise ValueError("targets must contain at least one non-ignored label")
        invalid = (valid & ((targets < 0) | (targets >= weight.shape[0]))).any()
        if bool(invalid.item()):
            raise ValueError("target outside output vocabulary")

        acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        log_z_parts = []
        target_parts = []
        for p0 in range(0, hidden.shape[0], position_chunk):
            p1 = min(p0 + position_chunk, hidden.shape[0])
            h = hidden[p0:p1]
            running_lse = torch.full(
                (p1 - p0,), -torch.inf, device=hidden.device, dtype=acc_dtype
            )
            local_targets = targets[p0:p1]
            target_logits = torch.zeros(
                (p1 - p0,), device=hidden.device, dtype=acc_dtype
            )
            for v0 in range(0, weight.shape[0], vocab_chunk):
                v1 = min(v0 + vocab_chunk, weight.shape[0])
                # Keep the projection's actual compute-dtype rounding for both
                # the normalizer and the target logit, matching dense F.linear.
                logits = F.linear(h, weight[v0:v1]).to(acc_dtype)
                tile_lse = torch.logsumexp(logits, dim=-1)
                running_lse = torch.logaddexp(running_lse, tile_lse)
                in_tile = (local_targets >= v0) & (local_targets < v1)
                rows = torch.arange(p1 - p0, device=hidden.device)[in_tile]
                cols = local_targets[in_tile] - v0
                target_logits[rows] = logits[rows, cols]
            local_valid = local_targets != ignore_index
            target_logits = torch.where(local_valid, target_logits, torch.zeros_like(target_logits))
            log_z_parts.append(running_lse)
            target_parts.append(target_logits)

        log_z = torch.cat(log_z_parts)
        target_logits = torch.cat(target_parts)
        per_position = torch.where(valid, log_z - target_logits, torch.zeros_like(log_z))
        loss = per_position.sum() / count
        ctx.save_for_backward(hidden, weight, targets, log_z)
        ctx.position_chunk = int(position_chunk)
        ctx.vocab_chunk = int(vocab_chunk)
        ctx.ignore_index = int(ignore_index)
        ctx.count = count
        ctx.acc_dtype = acc_dtype
        return loss.to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, targets, log_z = ctx.saved_tensors
        acc_dtype = ctx.acc_dtype
        scale = grad_output.to(acc_dtype) / ctx.count
        grad_hidden = torch.zeros(hidden.shape, device=hidden.device, dtype=acc_dtype)
        grad_weight = torch.empty_like(weight)
        for v0 in range(0, weight.shape[0], ctx.vocab_chunk):
            v1 = min(v0 + ctx.vocab_chunk, weight.shape[0])
            tile_grad = torch.zeros(
                (v1 - v0, weight.shape[1]), device=weight.device, dtype=acc_dtype
            )
            tile_weight = weight[v0:v1].to(acc_dtype)
            for p0 in range(0, hidden.shape[0], ctx.position_chunk):
                p1 = min(p0 + ctx.position_chunk, hidden.shape[0])
                h = hidden[p0:p1]
                local_targets = targets[p0:p1]
                logits = F.linear(h, weight[v0:v1]).to(acc_dtype)
                probabilities = torch.exp(logits - log_z[p0:p1, None])
                local_valid = local_targets != ctx.ignore_index
                in_tile = local_valid & (local_targets >= v0) & (local_targets < v1)
                rows = torch.arange(p1 - p0, device=hidden.device)[in_tile]
                cols = local_targets[in_tile] - v0
                probabilities[rows, cols] -= 1
                probabilities[~local_valid] = 0
                probabilities.mul_(scale)
                grad_hidden[p0:p1].add_(probabilities @ tile_weight)
                tile_grad.add_(probabilities.transpose(0, 1) @ h.to(acc_dtype))
            grad_weight[v0:v1] = tile_grad.to(weight.dtype)
        return grad_hidden.to(hidden.dtype), grad_weight, None, None, None, None


def streaming_vocab_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    position_chunk: int,
    vocab_chunk: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mean CE with online full-vocabulary logsumexp and tiled backward.

    The function is exact up to floating-point reduction order. Autocast is
    intentionally unsupported in this first research version.
    """
    if not isinstance(position_chunk, int) or not isinstance(vocab_chunk, int):
        raise TypeError("chunk sizes must be integers")
    return _StreamingVocabCrossEntropy.apply(
        hidden, weight, targets, position_chunk, vocab_chunk, ignore_index
    )
