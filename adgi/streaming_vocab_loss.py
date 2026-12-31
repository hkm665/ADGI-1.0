"""Streaming-vocabulary cross entropy with online log-sum-exp.

This isolated FP32 research prototype avoids materializing [positions, vocab]
logits or probabilities. It streams vocabulary tiles in forward and backward.
It is intentionally not integrated into the training stack.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class _StreamingVocabularyCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, position_chunk_size, vocab_chunk_size, ignore_index):
        if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
            raise ValueError("expected hidden [N,D], weight [V,D], targets [N]")
        if hidden.shape[0] != targets.numel() or hidden.shape[1] != weight.shape[1]:
            raise ValueError("incompatible hidden, weight, and target shapes")
        if hidden.device != weight.device or targets.device != hidden.device:
            raise ValueError("hidden, weight, and targets must share a device")
        if hidden.dtype != torch.float32 or weight.dtype != torch.float32:
            raise TypeError("streaming vocabulary prototype currently supports FP32 only")
        if targets.dtype != torch.int64:
            raise TypeError("targets must use torch.int64")
        if not isinstance(position_chunk_size, int) or position_chunk_size <= 0:
            raise ValueError("position_chunk_size must be positive")
        if not isinstance(vocab_chunk_size, int) or vocab_chunk_size <= 0:
            raise ValueError("vocab_chunk_size must be positive")

        valid = targets != int(ignore_index)
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            raise ValueError("targets must contain at least one non-ignored label")
        invalid = valid & ((targets < 0) | (targets >= weight.shape[0]))
        if bool(invalid.any().item()):
            raise ValueError("target outside output vocabulary")

        n_positions = hidden.shape[0]
        log_normalizers = torch.empty(n_positions, device=hidden.device, dtype=torch.float32)
        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)

        for p_start in range(0, n_positions, position_chunk_size):
            p_end = min(p_start + position_chunk_size, n_positions)
            h = hidden[p_start:p_end]
            target = targets[p_start:p_end]
            rows = p_end - p_start
            running_max = torch.full((rows,), -torch.inf, device=hidden.device)
            running_sum = torch.zeros((rows,), device=hidden.device)
            target_logit = torch.zeros((rows,), device=hidden.device)

            for v_start in range(0, weight.shape[0], vocab_chunk_size):
                v_end = min(v_start + vocab_chunk_size, weight.shape[0])
                logits = F.linear(h, weight[v_start:v_end])
                tile_max = logits.max(dim=-1).values
                next_max = torch.maximum(running_max, tile_max)
                running_sum = (
                    running_sum * torch.exp(running_max - next_max)
                    + torch.exp(logits - next_max[:, None]).sum(dim=-1)
                )
                running_max = next_max

                in_tile = (target >= v_start) & (target < v_end) & (target != int(ignore_index))
                local_target = (target - v_start).clamp(0, v_end - v_start - 1)
                selected = logits.gather(1, local_target[:, None]).squeeze(1)
                target_logit = torch.where(in_tile, selected, target_logit)

            lse = running_max + torch.log(running_sum)
            log_normalizers[p_start:p_end] = lse
            per_position = (lse - target_logit) * valid[p_start:p_end].to(torch.float32)
            loss_sum = loss_sum + per_position.sum()

        ctx.save_for_backward(hidden, weight, targets, log_normalizers)
        ctx.position_chunk_size = position_chunk_size
        ctx.vocab_chunk_size = vocab_chunk_size
        ctx.ignore_index = int(ignore_index)
        ctx.valid_count = valid_count
        return loss_sum / valid_count

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, targets, log_normalizers = ctx.saved_tensors
        grad_hidden = torch.zeros_like(hidden)
        grad_weight = torch.empty_like(weight)
        scale = grad_output.to(torch.float32) / ctx.valid_count
        p_size = ctx.position_chunk_size
        v_size = ctx.vocab_chunk_size
        ignore_index = ctx.ignore_index

        # Each vocabulary tile's complete gradient is accumulated over all
        # position chunks, then written once into the required dense grad tensor.
        for v_start in range(0, weight.shape[0], v_size):
            v_end = min(v_start + v_size, weight.shape[0])
            weight_tile = weight[v_start:v_end]
            grad_weight_tile = torch.zeros_like(weight_tile)
            for p_start in range(0, hidden.shape[0], p_size):
                p_end = min(p_start + p_size, hidden.shape[0])
                h = hidden[p_start:p_end]
                target = targets[p_start:p_end]
                logits = F.linear(h, weight_tile)
                probabilities = torch.exp(
                    logits - log_normalizers[p_start:p_end, None]
                )
                valid_rows = target != ignore_index
                in_tile = valid_rows & (target >= v_start) & (target < v_end)
                rows = torch.arange(p_end - p_start, device=hidden.device)[in_tile]
                cols = target[in_tile] - v_start
                probabilities[rows, cols] -= 1.0
                # Ignored targets contribute neither hidden nor weight gradients.
                probabilities[~valid_rows] = 0.0
                probabilities.mul_(scale)
                grad_hidden[p_start:p_end].add_(probabilities @ weight_tile)
                grad_weight_tile.add_(probabilities.transpose(0, 1) @ h)
            grad_weight[v_start:v_end] = grad_weight_tile

        return grad_hidden, grad_weight, None, None, None, None


def streaming_vocabulary_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    position_chunk_size: int,
    vocab_chunk_size: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Exact mean CE using online vocabulary log-sum-exp; FP32 research only."""
    return _StreamingVocabularyCrossEntropy.apply(
        hidden, weight, targets, position_chunk_size, vocab_chunk_size, ignore_index
    )
