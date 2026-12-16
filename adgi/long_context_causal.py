"""Causal chunked next-token training with request-local recurrent memory.

This module is intentionally separate from FullContextComputer:
FullContextComputer is a bidirectional evidence encoder; this trainer preserves
causal token order and optimizes per-token next-token cross entropy.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class CausalChunkMemoryReducer(nn.Module):
    """Compress past memory plus the current predictor chunk into fixed slots."""

    def __init__(self, d_model: int, n_heads: int, memory_slots: int) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("d_model must be positive and divisible by n_heads")
        if memory_slots <= 0:
            raise ValueError("memory_slots must be positive")
        self.queries = nn.Parameter(torch.empty(1, memory_slots, d_model))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=0.0
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, current_hidden: torch.Tensor, previous_memory: torch.Tensor | None = None
    ) -> torch.Tensor:
        if current_hidden.ndim != 3 or current_hidden.shape[1] == 0:
            raise ValueError("current_hidden must be non-empty [batch, sequence, d_model]")
        if previous_memory is not None:
            if (
                previous_memory.ndim != 3
                or previous_memory.shape[0] != current_hidden.shape[0]
                or previous_memory.shape[2] != current_hidden.shape[2]
                or previous_memory.device != current_hidden.device
                or previous_memory.dtype != current_hidden.dtype
            ):
                raise ValueError("previous_memory must match current hidden batch, width, device and dtype")
            source = torch.cat((previous_memory, current_hidden), dim=1)
        else:
            source = current_hidden
        queries = self.queries.to(dtype=current_hidden.dtype).expand(
            current_hidden.shape[0], -1, -1
        )
        reduced, _ = self.attention(
            queries, source, source, need_weights=False
        )
        return self.norm(queries + reduced)


class LongContextCausalTrainer(nn.Module):
    """Train next-token prediction over ordered chunks with causal memory.

    For a token stream x[0:T], predictor positions [0:T-1] are partitioned
    exactly once into chunks. Chunk i receives only memory produced from
    chunks < i. Its logits at position t predict x[t+1]. The final token is a
    target, never a predictor. No bidirectional future-chunk summary is used.

    V1 deliberately supports one unpadded stream per call. Callers must perform
    UTF-8 tokenization and retain a source/token manifest outside this module.
    """

    objective_id = "LONG_CONTEXT_CAUSAL_LM"

    def __init__(
        self,
        model: nn.Module,
        *,
        chunk_size: int = 2048,
        memory_slots: int = 32,
        moe_aux_loss_coefficient: float = 0.0,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        config = getattr(model, "config", None)
        if config is None:
            raise ValueError("model must expose a NativeTransformerConfig")
        if not getattr(config, "enable_lcsi", False):
            raise ValueError("LONG_CONTEXT_CAUSAL_LM requires enable_lcsi=True")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if chunk_size > config.max_seq_len:
            raise ValueError("chunk_size cannot exceed model max_seq_len")
        if isinstance(memory_slots, bool) or not isinstance(memory_slots, int) or memory_slots <= 0:
            raise ValueError("memory_slots must be a positive integer")
        if (
            isinstance(moe_aux_loss_coefficient, bool)
            or not isinstance(moe_aux_loss_coefficient, (int, float))
            or not torch.isfinite(torch.tensor(float(moe_aux_loss_coefficient))).item()
            or moe_aux_loss_coefficient < 0
        ):
            raise ValueError("moe_aux_loss_coefficient must be finite and non-negative")
        self.model = model
        self.chunk_size = chunk_size
        self.moe_aux_loss_coefficient = float(moe_aux_loss_coefficient)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.memory_reducer = CausalChunkMemoryReducer(
            config.d_model, config.n_heads, memory_slots
        ).to(
            device=model.token_embedding.weight.device,
            dtype=model.token_embedding.weight.dtype,
        )

    def _run_chunk(
        self,
        token_ids: torch.Tensor,
        position_ids: torch.Tensor,
        memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def run(ids: torch.Tensor, positions: torch.Tensor, state: torch.Tensor):
            kwargs: dict[str, Any] = {
                "position_ids": positions,
                "return_hidden_states": True,
                "compute_logits": True,
            }
            if state.shape[1]:
                kwargs["cognitive_state_vectors"] = state
                kwargs["cognitive_state_mask"] = torch.ones(
                    state.shape[:2], dtype=torch.bool, device=state.device
                )
                kwargs["cognitive_state_mode"] = "cross_attention"
            output = self.model(ids, **kwargs)
            hidden = output["hidden_states"]
            logits = output["logits"]
            aux = output.get("moe_aux_loss")
            if aux is None:
                aux = hidden.sum() * 0.0
            return logits, hidden, aux

        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(
                run, token_ids, position_ids, memory, use_reentrant=False
            )
        return run(token_ids, position_ids, memory)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        target_mask: torch.Tensor | None = None,
        return_chunk_logits: bool = False,
    ) -> dict[str, Any]:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 2:
            raise ValueError("input_ids must be [1, sequence] with at least two tokens")
        if input_ids.device != self.model.token_embedding.weight.device:
            raise ValueError("input_ids must be on the model device")
        if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
            raise ValueError("input_ids must use an integer dtype")
        if input_ids.min().item() < 0 or input_ids.max().item() >= self.model.config.vocab_size:
            raise ValueError("token ID outside model vocabulary")
        total_tokens = input_ids.shape[1]
        position_capacity = (
            getattr(self.model.config, "max_position_embeddings", None)
            or self.model.config.max_seq_len
        )
        if total_tokens > position_capacity:
            raise ValueError("token stream exceeds configured RoPE position capacity")
        if target_mask is None:
            target_mask = torch.ones(
                (1, total_tokens - 1), dtype=torch.bool, device=input_ids.device
            )
        else:
            if target_mask.shape != (1, total_tokens - 1) or target_mask.device != input_ids.device:
                raise ValueError("target_mask must have shape [1, sequence-1] on model device")
            if not torch.all((target_mask == 0) | (target_mask == 1)).item():
                raise ValueError("target_mask must contain only zero/one values")
            target_mask = target_mask.bool()
        if not target_mask.any().item():
            raise ValueError("target_mask must include at least one next-token target")

        memory = input_ids.new_empty((1, 0, self.model.config.d_model), dtype=self.model.token_embedding.weight.dtype)
        total_lm_sum: torch.Tensor | None = None
        total_moe_sum: torch.Tensor | None = None
        target_count = 0
        coverage = torch.zeros(total_tokens - 1, dtype=torch.int16, device=input_ids.device)
        chunk_logits: list[torch.Tensor] = []
        chunk_ranges: list[tuple[int, int]] = []

        # Partition predictor positions [0, T-1); each target x[t+1] is owned
        # by exactly one chunk, including every chunk boundary.
        for start in range(0, total_tokens - 1, self.chunk_size):
            stop = min(start + self.chunk_size, total_tokens - 1)
            ids = input_ids[:, start:stop]
            targets = input_ids[:, start + 1:stop + 1]
            mask = target_mask[:, start:stop]
            positions = torch.arange(
                start, stop, device=input_ids.device, dtype=torch.long
            )
            logits, hidden, moe_aux = self._run_chunk(ids, positions, memory)
            token_losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            ).reshape_as(targets)
            weighted = token_losses * mask.to(token_losses.dtype)
            chunk_sum = weighted.sum()
            chunk_count = int(mask.sum().item())
            total_lm_sum = chunk_sum if total_lm_sum is None else total_lm_sum + chunk_sum
            weighted_moe = moe_aux * chunk_count
            total_moe_sum = (
                weighted_moe if total_moe_sum is None else total_moe_sum + weighted_moe
            )
            target_count += chunk_count
            coverage[start:stop] += mask[0].to(coverage.dtype)
            chunk_ranges.append((start, stop))
            if return_chunk_logits:
                chunk_logits.append(logits)

            # Only predictor-token hidden states enter the state update.
            # No target token or future chunk is exposed to the reducer.
            memory = self.memory_reducer(hidden)

        if not torch.all(coverage[target_mask[0]] == 1).item() or torch.any(coverage[~target_mask[0]] != 0).item():
            raise RuntimeError("internal target ownership invariant violated")
        language_model_loss = total_lm_sum / max(target_count, 1)
        moe_aux_loss = total_moe_sum / max(target_count, 1)
        loss = language_model_loss + self.moe_aux_loss_coefficient * moe_aux_loss
        result: dict[str, Any] = {
            "loss": loss,
            "language_model_loss": language_model_loss,
            "moe_aux_loss": moe_aux_loss,
            "target_count": target_count,
            "target_coverage": coverage,
            "chunk_count": len(chunk_ranges),
            "chunk_target_ranges": chunk_ranges,
            "information_flow_mode": self.objective_id,
            "memory_slots": int(memory.shape[1]),
        }
        if return_chunk_logits:
            result["chunk_logits"] = chunk_logits
        return result

    def optimizer_step(
        self,
        input_ids: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        *,
        target_mask: torch.Tensor | None = None,
        max_grad_norm: float = 1.0,
    ) -> dict[str, float | int]:
        self.train()
        optimizer.zero_grad(set_to_none=True)
        output = self(input_ids, target_mask=target_mask)
        if not torch.isfinite(output["loss"]).item():
            raise FloatingPointError("LONG_CONTEXT_CAUSAL_LM produced a non-finite loss")
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
        optimizer.step()
        return {
            "loss": float(output["loss"].detach().item()),
            "language_model_loss": float(output["language_model_loss"].detach().item()),
            "moe_aux_loss": float(output["moe_aux_loss"].detach().item()),
            "target_count": int(output["target_count"]),
            "chunk_count": int(output["chunk_count"]),
        }
