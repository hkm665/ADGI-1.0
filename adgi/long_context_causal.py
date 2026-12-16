"""Strictly causal chunked next-token training for long ADGI token streams.

This objective is intentionally separate from FullContextComputer's
BIDIRECTIONAL_EVIDENCE objective. Each chunk may read only the bounded memory
produced by earlier chunks; its own summary becomes visible starting next chunk.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .inter_chunk_exchange import RequestLocalLatentReducer


class LongContextCausalTrainer(nn.Module):
    """Run every token through a shared decoder with bounded causal chunk memory.

    The first implementation accepts unpadded contiguous token streams. Chunk
    boundaries preserve the global next-token shift: the last logit in chunk i
    predicts the first token of chunk i+1. Every target position 1..T-1 is
    scored exactly once; the final input token has no target.
    """

    objective_id = "LONG_CONTEXT_CAUSAL_LM"

    def __init__(
        self,
        model: nn.Module,
        *,
        chunk_size: int = 1024,
        memory_slots: int = 16,
        chunk_latent_count: int = 4,
    ) -> None:
        super().__init__()
        for name, value in (
            ("chunk_size", chunk_size),
            ("memory_slots", memory_slots),
            ("chunk_latent_count", chunk_latent_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if chunk_size > model.config.max_seq_len:
            raise ValueError("chunk_size cannot exceed model max_seq_len")
        if not model.config.enable_lcsi:
            raise ValueError("LONG_CONTEXT_CAUSAL_LM requires model.config.enable_lcsi=True")
        if model.config.d_model % model.config.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_latent_count = chunk_latent_count
        self.chunk_queries = nn.Parameter(
            torch.empty(1, chunk_latent_count, model.config.d_model)
        )
        nn.init.normal_(self.chunk_queries, mean=0.0, std=0.02)
        self.chunk_compressor = nn.MultiheadAttention(
            model.config.d_model, model.config.n_heads,
            batch_first=True, dropout=0.0,
        )
        self.chunk_norm = nn.LayerNorm(model.config.d_model)
        self.memory_reducer = RequestLocalLatentReducer(
            model.config.d_model, model.config.n_heads, memory_slots,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if input_ids.ndim != 2 or input_ids.shape[0] <= 0 or input_ids.shape[1] < 2:
            raise ValueError("input_ids must be [batch, sequence] with at least two tokens")
        if input_ids.device != self.model.token_embedding.weight.device:
            raise ValueError("input_ids must be on the model device")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
                raise ValueError("attention_mask must match input_ids and device")
            if not torch.all(attention_mask == 1).item():
                raise ValueError("v1 requires unpadded contiguous token streams; padding is not silently scored")
        total_tokens = input_ids.shape[1]
        position_capacity = (
            getattr(self.model.config, "max_position_embeddings", None)
            or self.model.config.max_seq_len
        )
        if total_tokens > position_capacity:
            raise ValueError("token stream exceeds configured max_position_embeddings")
        if input_ids.numel() and (
            input_ids.min().item() < 0 or input_ids.max().item() >= self.model.config.vocab_size
        ):
            raise ValueError("token ID outside model vocabulary")

        memory = None
        loss_numerator = None
        target_count = 0
        chunk_target_counts: list[int] = []
        chunk_ranges: list[tuple[int, int]] = []
        chunk_hidden_checksums: list[torch.Tensor] = []
        moe_aux_numerator = None
        moe_aux_chunks = 0

        for start in range(0, total_tokens, self.chunk_size):
            end = min(start + self.chunk_size, total_tokens)
            chunk_ids = input_ids[:, start:end]
            positions = torch.arange(start, end, device=input_ids.device, dtype=torch.long)
            model_kwargs: dict[str, Any] = {
                "position_ids": positions,
                "return_hidden_states": True,
                "compute_logits": True,
            }
            if memory is not None:
                model_kwargs.update(
                    cognitive_state_vectors=memory,
                    cognitive_state_mask=torch.ones(
                        memory.shape[:2], device=memory.device, dtype=torch.bool,
                    ),
                    cognitive_state_mode="cross_attention",
                )
            output = self.model(chunk_ids, **model_kwargs)
            logits = output["logits"]
            hidden = output["hidden_states"]
            chunk_hidden_checksums.append(hidden.detach().float().sum())

            # Global shift: input[t] predicts input[t+1], including the
            # cross-chunk boundary target at position end.
            count = min(end - start, total_tokens - start - 1)
            if count > 0:
                targets = input_ids[:, start + 1:start + count + 1]
                token_loss = F.cross_entropy(
                    logits[:, :count, :].contiguous().view(-1, logits.shape[-1]),
                    targets.contiguous().view(-1),
                    reduction="sum",
                )
                loss_numerator = token_loss if loss_numerator is None else loss_numerator + token_loss
                target_count += count * input_ids.shape[0]
            chunk_target_counts.append(count * input_ids.shape[0])
            chunk_ranges.append((start, end))

            aux = output.get("moe_aux_loss")
            if aux is not None:
                weighted = aux * max(count, 1)
                moe_aux_numerator = weighted if moe_aux_numerator is None else moe_aux_numerator + weighted
                moe_aux_chunks += max(count, 1)

            # This chunk's memory is deliberately not passed into its own
            # forward. It becomes readable only by the next chunk.
            queries = self.chunk_queries.expand(input_ids.shape[0], -1, -1)
            chunk_latents, _ = self.chunk_compressor(
                queries, hidden, hidden, need_weights=False,
            )
            chunk_latents = self.chunk_norm(queries + chunk_latents)
            chunk_mask = torch.ones(
                chunk_latents.shape[:2], device=chunk_latents.device, dtype=torch.bool,
            )
            memory = self.memory_reducer(
                chunk_latents, chunk_mask, previous_latents=memory,
            )

        if target_count <= 0 or loss_numerator is None:
            raise ValueError("no valid next-token targets")
        lm_loss = loss_numerator / target_count
        moe_aux_loss = (
            moe_aux_numerator / max(moe_aux_chunks, 1)
            if moe_aux_numerator is not None else lm_loss.new_zeros(())
        )
        return {
            "loss": lm_loss + moe_aux_loss * getattr(self.model.config, "moe_aux_loss_coefficient", 0.0),
            "lm_loss": lm_loss,
            "moe_aux_loss": moe_aux_loss,
            "objective_id": self.objective_id,
            "processed_tokens": total_tokens * input_ids.shape[0],
            "target_tokens": target_count,
            "target_coverage": target_count,
            "target_coverage_exactly_once": target_count == (total_tokens - 1) * input_ids.shape[0],
            "chunk_ranges": chunk_ranges,
            "chunk_hidden_checksums": torch.stack(chunk_hidden_checksums),
            "chunk_target_counts": chunk_target_counts,
            "memory_state": memory,
            "memory_updates": len(chunk_ranges),
            "executed_token_layer_evaluations": (
                total_tokens * input_ids.shape[0] * self.model.config.n_layers
            ),
            "direct_attention_span": self.chunk_size,
        }
