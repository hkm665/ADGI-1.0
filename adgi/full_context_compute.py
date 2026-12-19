"""Full-context computation over chunked requests.

Every valid input token is run through the shared Transformer stack. Chunk
representations are then globally fused into learned context latents, which
can be supplied to the model's LCSI cross-attention path. This is computation,
not retrieval: no chunk is discarded based on a query.
"""
from __future__ import annotations

import sys

if __name__ == "__main__" and "--help" in sys.argv:
    print((__doc__ or "").strip())
    print("\nThis is a native library component, not a standalone CLI.")
    print("Install native support with: pip install 'adgi[native]'")
    raise SystemExit(0)

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from adgi.context_intake import verify_context_manifest
from adgi.context_budget import (
    CANONICAL_CONTEXT_WINDOW_TOKENS,
    calculate_context_budget_from_token_count,
)
from adgi.inter_chunk_exchange import RequestLocalLatentReducer


class FullContextComputer(nn.Module):
    """Encode every token in a long request with bounded per-pass attention.

    The wrapped model must have enable_lcsi=True. Every valid token is
    processed by the same complete shared model stack. The default path
    compresses each chunk into multiple learned local latents and fuses them
    into a global latent bank. With exchange_interval>0, PICE exchanges
    request-local global latents between layer ranges. Pass the returned
    vectors to normal forward/generate calls using
    cognitive_state_mode="cross_attention".
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        chunk_size: int = 2048,
        chunk_batch_size: int = 4,
        chunk_latent_count: int = 4,
        latent_count: int = 32,
        gradient_checkpointing: bool = True,
        exchange_interval: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(chunk_batch_size, bool) or not isinstance(chunk_batch_size, int) or chunk_batch_size <= 0:
            raise ValueError("chunk_batch_size must be a positive integer")
        if isinstance(chunk_latent_count, bool) or not isinstance(chunk_latent_count, int) or chunk_latent_count <= 0:
            raise ValueError("chunk_latent_count must be a positive integer")
        if isinstance(latent_count, bool) or not isinstance(latent_count, int) or latent_count <= 0:
            raise ValueError("latent_count must be a positive integer")
        if isinstance(exchange_interval, bool) or not isinstance(exchange_interval, int) or exchange_interval < 0:
            raise ValueError("exchange_interval must be a non-negative integer")
        config = getattr(model, "config", None)
        if config is None or not getattr(config, "enable_lcsi", False):
            raise ValueError("full-context computation requires a model configured with enable_lcsi=True")
        if exchange_interval > 0:
            layer_count = getattr(config, "n_layers", None)
            if isinstance(layer_count, bool) or not isinstance(layer_count, int) or layer_count <= 0:
                raise ValueError(
                    "periodic exchange requires a model config with a positive n_layers"
                )
            if exchange_interval > layer_count:
                raise ValueError("exchange_interval cannot exceed model layer count")
        if chunk_size > config.max_seq_len:
            raise ValueError("chunk_size cannot exceed model max_seq_len")
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_batch_size = chunk_batch_size
        self.chunk_latent_count = chunk_latent_count
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.exchange_interval = exchange_interval
        device = model.token_embedding.weight.device
        dtype = model.token_embedding.weight.dtype
        self.latent_queries = nn.Parameter(
            torch.empty(1, latent_count, config.d_model, device=device, dtype=dtype)
        )
        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)
        self.chunk_latent_queries = nn.Parameter(
            torch.empty(1, chunk_latent_count, config.d_model, device=device, dtype=dtype)
        )
        nn.init.normal_(self.chunk_latent_queries, mean=0.0, std=0.02)
        self.chunk_fusion = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            batch_first=True,
            dropout=0.0,
            device=device,
            dtype=dtype,
        )
        self.chunk_fusion_norm = nn.LayerNorm(config.d_model, device=device, dtype=dtype)
        self.global_fusion = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            batch_first=True,
            dropout=0.0,
            device=device,
            dtype=dtype,
        )
        self.fusion_norm = nn.LayerNorm(config.d_model, device=device, dtype=dtype)
        self.inter_chunk_reducer = (
            RequestLocalLatentReducer(
                config.d_model, config.n_heads, latent_count,
            ).to(device=device, dtype=dtype)
            if exchange_interval > 0 else None
        )

    @staticmethod
    def _chunk_position_encoding(index: int, width: int, *, device, dtype) -> torch.Tensor:
        position = torch.tensor(float(index), device=device, dtype=torch.float32)
        dimensions = torch.arange(width, device=device, dtype=torch.float32)
        rates = torch.pow(10000.0, -(2.0 * torch.floor(dimensions / 2.0)) / width)
        angles = position * rates
        encoding = torch.where((dimensions.to(torch.long) % 2) == 0, torch.sin(angles), torch.cos(angles))
        return encoding.to(dtype)

    def _position_ids_for_chunks(
        self,
        chunk_indices: list[int],
        *,
        valid_tokens: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Build per-request positions over valid tokens in [chunk, batch] order.

        Padding does not consume semantic positions. Masked slots reuse the
        preceding valid position (or zero before the first valid token), and
        right-padding added to a partial chunk uses that request's last valid
        position. This keeps positions stable under batch padding.
        """
        batch_size, sequence_length = valid_tokens.shape
        valid_counts = valid_tokens.sum(dim=1, dtype=torch.long)
        global_positions = valid_tokens.to(torch.long).cumsum(dim=1) - 1
        global_positions = global_positions.clamp_min(0)
        last_positions = (valid_counts - 1).clamp_min(0)
        rows: list[torch.Tensor] = []
        for chunk_index in chunk_indices:
            start = chunk_index * self.chunk_size
            end = min(start + self.chunk_size, sequence_length)
            positions = global_positions[:, start:end]
            padding = self.chunk_size - positions.shape[1]
            if padding:
                positions = torch.cat(
                    (positions, last_positions[:, None].expand(-1, padding)),
                    dim=1,
                )
            rows.append(positions.to(device=device, dtype=torch.long))
        if not rows:
            raise ValueError("chunk_indices must not be empty")
        return torch.cat(rows, dim=0)

    def _encode_chunk(
        self, token_ids: torch.Tensor, mask: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        output = self.model(
            token_ids,
            attention_mask=mask,
            position_ids=position_ids,
            return_hidden_states=True,
            compute_logits=False,
        )
        hidden = output["hidden_states"]
        # Preserve the context-side MoE balance objective. Dense models return
        # a graph-connected zero so the aggregation path remains uniform.
        aux_loss = output.get("moe_aux_loss")
        if aux_loss is None:
            aux_loss = hidden.sum() * 0.0
        # Keep router telemetry detached and attributable to its microbatch;
        # the differentiable objective is carried separately in aux_loss.
        router_stats = [
            {
                key: value.detach() if isinstance(value, torch.Tensor) else value
                for key, value in row.items()
            }
            for row in output.get("moe_router_stats", [])
        ]
        return hidden, aux_loss, router_stats

    def _forward_periodic_exchange(
        self,
        input_ids: torch.Tensor,
        valid_tokens: torch.Tensor,
    ) -> dict[str, Any]:
        """Retain chunk hidden states and exchange request-local latents by layer range."""
        batch_size, sequence_length = input_ids.shape
        chunk_starts = list(range(0, sequence_length, self.chunk_size))
        hidden_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []
        for start in chunk_starts:
            end = min(start + self.chunk_size, sequence_length)
            ids = input_ids[:, start:end]
            mask = valid_tokens[:, start:end]
            padding = self.chunk_size - ids.shape[1]
            if padding:
                ids = F.pad(ids, (0, padding), value=0)
                mask = F.pad(mask, (0, padding), value=False)
            hidden_chunks.append(self.model.token_embedding(ids))
            mask_chunks.append(mask)

        reducer = self.inter_chunk_reducer
        if reducer is None or self.exchange_interval <= 0:
            raise RuntimeError("periodic exchange path requires an enabled latent reducer")
        latents = reducer.latent_queries.expand(batch_size, -1, -1)
        latent_mask = torch.ones(
            latents.shape[:2], device=input_ids.device, dtype=torch.bool,
        )
        ranges = [
            (start, min(start + self.exchange_interval, self.model.config.n_layers))
            for start in range(0, self.model.config.n_layers, self.exchange_interval)
        ]
        aux_numerator: torch.Tensor | None = None
        aux_denominator = 0
        router_stats_by_stage: list[list[list[dict[str, Any]]]] = []

        for layer_start, layer_end in ranges:
            stage_stats: list[list[dict[str, Any]]] = []
            for group_start in range(0, len(chunk_starts), self.chunk_batch_size):
                group_indices = list(range(
                    group_start,
                    min(group_start + self.chunk_batch_size, len(chunk_starts)),
                ))
                flat_hidden = torch.cat(
                    [hidden_chunks[index] for index in group_indices], dim=0
                )
                flat_mask = torch.cat(
                    [mask_chunks[index] for index in group_indices], dim=0
                )
                group_valid_tokens = int(flat_mask.sum().item())
                if (
                    getattr(self.model.config, "ffn_type", "swiglu") == "moe"
                    and group_valid_tokens > self.model.config.moe_max_routed_tokens
                ):
                    raise ValueError(
                        "periodic exchange chunk microbatch exceeds MoE max_routed_tokens; "
                        "reduce chunk_size, chunk_batch_size, or request batch size"
                    )
                # Do not run the expensive Transformer on empty [chunk, request]
                # rows created by ragged batches. Keep the same flattened row order
                # for hidden states, masks, RoPE positions and request-local latents.
                active_rows = torch.nonzero(flat_mask.any(dim=1), as_tuple=True)[0]
                group_latents = latents.unsqueeze(0).expand(
                    len(group_indices), -1, -1, -1
                ).reshape(len(group_indices) * batch_size, latents.shape[1], latents.shape[2])
                group_latent_mask = latent_mask.unsqueeze(0).expand(
                    len(group_indices), -1, -1
                ).reshape(len(group_indices) * batch_size, latent_mask.shape[1])
                # RoPE semantic positions are absolute within the original request;
                # KV-cache append offsets remain a separate attention concern.
                group_position_ids = self._position_ids_for_chunks(
                    group_indices,
                    valid_tokens=valid_tokens,
                    device=input_ids.device,
                )
                active_hidden = flat_hidden.index_select(0, active_rows)
                active_mask = flat_mask.index_select(0, active_rows)
                active_latents = group_latents.index_select(0, active_rows)
                active_latent_mask = group_latent_mask.index_select(0, active_rows)
                active_position_ids = group_position_ids.index_select(0, active_rows)

                def run_range(
                    hidden, mask, state, state_mask, position_ids,
                    _layer_start=layer_start, _layer_end=layer_end,
                ):
                    result = self.model.forward_layer_range(
                        hidden,
                        layer_start=_layer_start,
                        layer_end=_layer_end,
                        attention_mask=mask,
                        cognitive_state_vectors=state,
                        cognitive_state_mask=state_mask,
                        cognitive_state_mode="cross_attention",
                        position_ids=position_ids,
                    )
                    aux = result.get("moe_aux_loss")
                    if aux is None:
                        aux = result["hidden_states"].sum() * 0.0
                    return result["hidden_states"], aux, result.get("moe_router_stats", [])
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    active_hidden_out, aux_loss, router_stats = checkpoint(
                        run_range, active_hidden, active_mask, active_latents,
                        active_latent_mask, active_position_ids, use_reentrant=False,
                    )
                else:
                    active_hidden_out, aux_loss, router_stats = run_range(
                        active_hidden, active_mask, active_latents,
                        active_latent_mask, active_position_ids,
                    )
                hidden_out = active_hidden_out.new_zeros(flat_hidden.shape).index_copy(
                    0, active_rows, active_hidden_out,
                )
                if group_valid_tokens:
                    range_layers = layer_end - layer_start
                    token_layer_weight = group_valid_tokens * range_layers
                    weighted_aux = aux_loss * token_layer_weight
                    aux_numerator = (
                        weighted_aux if aux_numerator is None
                        else aux_numerator + weighted_aux
                    )
                    aux_denominator += token_layer_weight
                stage_stats.append([
                    {
                        key: value.detach() if isinstance(value, torch.Tensor) else value
                        for key, value in row.items()
                    }
                    for row in router_stats
                ])
                restored = hidden_out.reshape(
                    len(group_indices), batch_size, self.chunk_size, -1
                )
                for local_index, chunk_index in enumerate(group_indices):
                    hidden_chunks[chunk_index] = restored[local_index]

            summaries: list[torch.Tensor | None] = [None] * len(chunk_starts)
            valid_chunks: list[torch.Tensor | None] = [None] * len(chunk_starts)
            local_latents_by_chunk: list[torch.Tensor | None] = [None] * len(chunk_starts)
            # Batch the local Perceiver compressor across independent chunks;
            # this avoids one tiny attention launch per chunk and exchange stage.
            for compression_start in range(0, len(chunk_starts), self.chunk_batch_size):
                compression_indices = list(range(
                    compression_start,
                    min(compression_start + self.chunk_batch_size, len(chunk_starts)),
                ))
                flat_hidden = torch.cat(
                    [hidden_chunks[index] for index in compression_indices], dim=0
                )
                flat_masks = torch.cat(
                    [mask_chunks[index] for index in compression_indices], dim=0
                )
                chunk_queries = self.chunk_latent_queries.expand(
                    flat_hidden.shape[0], -1, -1
                )
                safe_mask = flat_masks.clone()
                empty_rows = ~safe_mask.any(dim=1)
                safe_hidden = flat_hidden
                if empty_rows.any():
                    safe_mask[empty_rows, 0] = True
                    safe_hidden = flat_hidden.clone()
                    safe_hidden[empty_rows, 0, :] = 0.0
                local_latents, _ = self.chunk_fusion(
                    chunk_queries,
                    safe_hidden,
                    safe_hidden,
                    key_padding_mask=~safe_mask,
                    need_weights=False,
                )
                local_latents = self.chunk_fusion_norm(chunk_queries + local_latents)
                if empty_rows.any():
                    local_latents = local_latents.masked_fill(
                        empty_rows[:, None, None], 0.0
                    )
                local_latents = local_latents.reshape(
                    len(compression_indices), batch_size, self.chunk_latent_count, -1
                )
                for local_index, chunk_index in enumerate(compression_indices):
                    position = self._chunk_position_encoding(
                        chunk_index, local_latents.shape[-1],
                        device=local_latents.device, dtype=local_latents.dtype,
                    )
                    local_chunk_latents = local_latents[local_index] + position
                    local_latents_by_chunk[chunk_index] = local_chunk_latents
                    summaries[chunk_index] = local_chunk_latents.mean(dim=1)
                    valid_chunks[chunk_index] = mask_chunks[chunk_index].any(dim=1)
            summaries = [value for value in summaries if value is not None]
            valid_chunks = [value for value in valid_chunks if value is not None]
            local_latents_by_chunk = [
                value for value in local_latents_by_chunk if value is not None
            ]
            chunk_states = torch.stack(summaries, dim=1)
            chunk_mask = torch.stack(valid_chunks, dim=1)
            chunk_latents = torch.stack(local_latents_by_chunk, dim=1)
            chunk_latent_mask = chunk_mask.repeat_interleave(self.chunk_latent_count, dim=1)
            flat_chunk_latents = chunk_latents.reshape(
                batch_size, len(chunk_starts) * self.chunk_latent_count, -1
            )
            latents = reducer(
                flat_chunk_latents, chunk_latent_mask, previous_latents=latents,
            )
            router_stats_by_stage.append(stage_stats)

        latent_mask = torch.ones(
            latents.shape[:2], device=input_ids.device, dtype=torch.bool,
        )
        if aux_numerator is None:
            context_moe_aux_loss = latents.sum() * 0.0
        else:
            # aux_denominator already accumulates valid-token counts across
            # every range and microbatch, so divide exactly once.
            context_moe_aux_loss = aux_numerator / max(aux_denominator, 1)
        return {
            "information_flow_mode": "BIDIRECTIONAL_EVIDENCE",
            "moe_aux_loss": context_moe_aux_loss,
            "moe_aux_loss_scope": "valid-token-layer-weighted mean across layer ranges and chunk microbatches",
            "moe_router_stats_by_stage": router_stats_by_stage,
            "cognitive_state_vectors": latents,
            "cognitive_state_mask": latent_mask,
            "chunk_states": chunk_states,
            "chunk_mask": chunk_mask,
            "chunk_latents": flat_chunk_latents,
            "chunk_latent_mask": chunk_latent_mask,
            "chunk_latent_count": self.chunk_latent_count,
            "processed_tokens": valid_tokens.sum(dim=1),
            "processed_chunks": chunk_mask.sum(dim=1),
            "chunk_token_counts": torch.stack(
                [mask.sum(dim=1) for mask in mask_chunks], dim=1
            ),
            "chunk_batch_size": self.chunk_batch_size,
            "exchange_interval": self.exchange_interval,
            "exchange_count": len(ranges),
            "executed_token_layer_evaluations": (
                valid_tokens.sum(dim=1) * self.model.config.n_layers
            ),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if input_ids.ndim != 2 or input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if input_ids.device != self.model.token_embedding.weight.device:
            raise ValueError("input_ids must be on the model device")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
            raise ValueError("attention_mask must match input_ids and share its device")
        if not torch.all((attention_mask == 0) | (attention_mask == 1)).item():
            raise ValueError("attention_mask must contain only zero/one values")
        valid_tokens = attention_mask.bool()
        if not valid_tokens.any(dim=1).all().item():
            raise ValueError("every request in the batch must contain at least one valid context token")

        batch_size, sequence_length = input_ids.shape
        position_capacity = (
            getattr(self.model.config, "max_position_embeddings", None)
            or self.model.config.max_seq_len
        )
        valid_token_counts = valid_tokens.sum(dim=1)
        if int(valid_token_counts.max().item()) > position_capacity:
            raise ValueError(
                "valid input token count exceeds max_position_embeddings"
            )

        # Compact each request independently in original token order before
        # physical chunking. This makes chunk membership invariant to left
        # padding and interior mask holes while retaining a reversible mapping
        # from compacted positions to caller-supplied source columns.
        compacted_length = int(valid_token_counts.max().item())
        source_positions = torch.arange(
            sequence_length, device=input_ids.device, dtype=torch.long,
        ).expand(batch_size, -1)
        compact_positions = valid_tokens.to(torch.long).cumsum(dim=1) - 1
        scatter_positions = compact_positions.clamp_min(0)
        valid_values = valid_tokens.to(torch.long)
        compacted_input_ids = input_ids.new_zeros((batch_size, compacted_length))
        compacted_input_ids.scatter_add_(
            1, scatter_positions, input_ids * valid_values.to(input_ids.dtype),
        )
        # Encode source index + 1 so zero remains the "no valid source" value;
        # integer scatter-add avoids per-row nonzero()/host synchronization.
        encoded_source_positions = torch.zeros(
            (batch_size, compacted_length), dtype=torch.long, device=input_ids.device,
        )
        encoded_source_positions.scatter_add_(
            1, scatter_positions, (source_positions + 1) * valid_values,
        )
        source_position_indices = encoded_source_positions - 1
        input_ids = compacted_input_ids
        valid_tokens = (
            torch.arange(compacted_length, device=input_ids.device)[None, :]
            < valid_token_counts[:, None]
        )
        batch_size, sequence_length = input_ids.shape

        if self.exchange_interval > 0:
            result = self._forward_periodic_exchange(input_ids, valid_tokens)
            result["source_position_indices"] = source_position_indices
            return result
        chunk_starts = list(range(0, sequence_length, self.chunk_size))
        summaries: list[torch.Tensor | None] = [None] * len(chunk_starts)
        chunk_latents_by_index: list[torch.Tensor | None] = [None] * len(chunk_starts)
        chunk_validity: list[torch.Tensor | None] = [None] * len(chunk_starts)
        chunk_lengths: list[torch.Tensor | None] = [None] * len(chunk_starts)
        weighted_aux_loss: torch.Tensor | None = None
        total_valid_tokens = 0
        router_stats_by_microbatch: list[list[dict[str, Any]]] = []

        # Micro-batch independent windows to reduce per-chunk kernel launches
        # and improve device occupancy while keeping activation memory bounded.
        for group_start in range(0, len(chunk_starts), self.chunk_batch_size):
            group_indices = list(range(group_start, min(group_start + self.chunk_batch_size, len(chunk_starts))))
            ids_group: list[torch.Tensor] = []
            masks_group: list[torch.Tensor] = []
            for chunk_index in group_indices:
                start = chunk_starts[chunk_index]
                end = min(start + self.chunk_size, sequence_length)
                ids = input_ids[:, start:end]
                mask = valid_tokens[:, start:end]
                padding = self.chunk_size - ids.shape[1]
                if padding:
                    ids = F.pad(ids, (0, padding), value=0)
                    mask = F.pad(mask, (0, padding), value=False)
                ids_group.append(ids)
                masks_group.append(mask)

            # Flatten in [chunk, batch] order and restore after model execution.
            flat_ids = torch.cat(ids_group, dim=0)
            flat_mask = torch.cat(masks_group, dim=0)
            valid_microbatch_tokens = int(flat_mask.sum().item())
            if (
                getattr(self.model.config, "ffn_type", "swiglu") == "moe"
                and valid_microbatch_tokens > self.model.config.moe_max_routed_tokens
            ):
                raise ValueError(
                    "chunk microbatch exceeds MoE max_routed_tokens; reduce "
                    "chunk_size, chunk_batch_size, or request batch size"
                )
            group_position_ids = self._position_ids_for_chunks(
                group_indices,
                valid_tokens=valid_tokens,
                device=input_ids.device,
            )
            # Skip all-empty chunk/request rows before the deep Transformer stack.
            # index_copy is out-of-place so gradients still flow to every active row.
            active_rows = torch.nonzero(flat_mask.any(dim=1), as_tuple=True)[0]
            active_ids = flat_ids.index_select(0, active_rows)
            active_mask = flat_mask.index_select(0, active_rows)
            active_position_ids = group_position_ids.index_select(0, active_rows)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                active_hidden, aux_loss, router_stats = checkpoint(
                    self._encode_chunk, active_ids, active_mask, active_position_ids,
                    use_reentrant=False,
                )
            else:
                active_hidden, aux_loss, router_stats = self._encode_chunk(
                    active_ids, active_mask, active_position_ids,
                )
            hidden = active_hidden.new_zeros(
                (flat_ids.shape[0], self.chunk_size, active_hidden.shape[-1])
            ).index_copy(0, active_rows, active_hidden)
            router_stats_by_microbatch.append(router_stats)
            group_valid_tokens = int(flat_mask.sum().item())
            if group_valid_tokens:
                weighted_aux = aux_loss * group_valid_tokens
                weighted_aux_loss = (
                    weighted_aux if weighted_aux_loss is None
                    else weighted_aux_loss + weighted_aux
                )
                total_valid_tokens += group_valid_tokens
            hidden = hidden.reshape(len(ids_group) * batch_size, self.chunk_size, -1)
            masks = torch.stack(masks_group, dim=0).reshape(
                len(ids_group) * batch_size, self.chunk_size
            )
            chunk_queries = self.chunk_latent_queries.expand(
                len(ids_group) * batch_size, -1, -1
            )
            safe_masks = masks.clone()
            empty_rows = ~safe_masks.any(dim=1)
            if empty_rows.any():
                safe_masks[empty_rows, 0] = True
                hidden = hidden.clone()
                hidden[empty_rows, 0, :] = 0.0
            local_latents, _ = self.chunk_fusion(
                chunk_queries,
                hidden,
                hidden,
                key_padding_mask=~safe_masks,
                need_weights=False,
            )
            local_latents = self.chunk_fusion_norm(chunk_queries + local_latents)
            if empty_rows.any():
                local_latents = local_latents.masked_fill(empty_rows[:, None, None], 0.0)
            local_latents = local_latents.reshape(
                len(ids_group), batch_size, self.chunk_latent_count, -1
            )
            masks_by_chunk = masks.reshape(len(ids_group), batch_size, self.chunk_size)
            lengths_by_chunk = masks_by_chunk.sum(dim=2)
            valid_by_chunk = masks_by_chunk.any(dim=2)

            for local_index, chunk_index in enumerate(group_indices):
                position = self._chunk_position_encoding(
                    chunk_index, local_latents.shape[-1],
                    device=local_latents.device, dtype=local_latents.dtype,
                )
                chunk_latents = local_latents[local_index] + position
                chunk_latents_by_index[chunk_index] = chunk_latents
                summaries[chunk_index] = chunk_latents.mean(dim=1)
                chunk_validity[chunk_index] = valid_by_chunk[local_index]
                chunk_lengths[chunk_index] = lengths_by_chunk[local_index]

        summaries = [value for value in summaries if value is not None]
        chunk_latents_by_index = [
            value for value in chunk_latents_by_index if value is not None
        ]
        chunk_validity = [value for value in chunk_validity if value is not None]
        chunk_lengths = [value for value in chunk_lengths if value is not None]
        chunk_states = torch.stack(summaries, dim=1)
        chunk_mask = torch.stack(chunk_validity, dim=1)
        chunk_latents = torch.cat(chunk_latents_by_index, dim=1)
        chunk_latent_mask = chunk_mask.repeat_interleave(self.chunk_latent_count, dim=1)
        queries = self.latent_queries.expand(input_ids.shape[0], -1, -1)
        fused, _ = self.global_fusion(
            queries,
            chunk_latents,
            chunk_latents,
            key_padding_mask=~chunk_latent_mask,
            need_weights=False,
        )
        latents = self.fusion_norm(queries + fused)
        latent_mask = torch.ones(latents.shape[:2], device=input_ids.device, dtype=torch.bool)
        if weighted_aux_loss is None:
            context_moe_aux_loss = latents.sum() * 0.0
        else:
            context_moe_aux_loss = weighted_aux_loss / max(total_valid_tokens, 1)
        return {
            "information_flow_mode": "BIDIRECTIONAL_EVIDENCE",
            "moe_aux_loss": context_moe_aux_loss,
            "moe_aux_loss_scope": "token-weighted mean of per-chunk-microbatch router balance losses",
            "moe_router_stats_by_microbatch": router_stats_by_microbatch,
            "cognitive_state_vectors": latents,
            "cognitive_state_mask": latent_mask,
            "chunk_states": chunk_states,
            "chunk_mask": chunk_mask,
            "chunk_latents": chunk_latents,
            "chunk_latent_mask": chunk_latent_mask,
            "chunk_latent_count": self.chunk_latent_count,
            "processed_tokens": valid_tokens.sum(dim=1),
            "processed_chunks": chunk_mask.sum(dim=1),
            "chunk_token_counts": torch.stack(chunk_lengths, dim=1),
            "chunk_batch_size": self.chunk_batch_size,
            "source_position_indices": source_position_indices,
        }


def estimate_full_context_compute(
    config: Any,
    *,
    token_count: int,
    chunk_size: int,
    batch_size: int = 1,
    latent_count: int = 32,
    chunk_latent_count: int = 4,
    exchange_interval: int = 0,
    target_tokens: int = 0,
    target_batch_size: int | None = None,
    request_token_counts: list[int] | None = None,
) -> dict[str, Any]:
    """Return transparent operation-count estimates, never a latency prediction.

    Attention interaction counts include query heads but exclude projection
    matrices. FFN MACs count the three SwiGLU linear maps; MoE multiplies this
    by top-k because each selected expert has the same configured width.
    """
    if target_batch_size is None:
        target_batch_size = batch_size
    values = {
        "token_count": token_count, "chunk_size": chunk_size,
        "batch_size": batch_size, "target_batch_size": target_batch_size,
        "latent_count": latent_count, "chunk_latent_count": chunk_latent_count,
        "exchange_interval": exchange_interval, "target_tokens": target_tokens,
    }
    for name, value in values.items():
        minimum = 0 if name in ("target_tokens", "exchange_interval") else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if chunk_size > config.max_seq_len:
        raise ValueError("chunk_size cannot exceed model max_seq_len")
    if request_token_counts is None:
        per_request_tokens = [token_count] * batch_size
    else:
        if not isinstance(request_token_counts, list) or len(request_token_counts) != batch_size:
            raise ValueError("request_token_counts must be a list with one count per batch row")
        for index, count in enumerate(request_token_counts):
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or count > token_count:
                raise ValueError(f"request_token_counts[{index}] must be in [1, token_count]")
        per_request_tokens = request_token_counts
        if max(per_request_tokens) != token_count:
            raise ValueError("token_count must equal the maximum request_token_counts value")
    lengths = [
        min(chunk_size, token_count - start)
        for start in range(0, token_count, chunk_size)
    ]
    chunks = len(lengths)
    # Empty request/chunk rows are filtered before the Transformer stack.
    active_chunk_rows = sum(
        sum(request_tokens > start for request_tokens in per_request_tokens)
        for start in range(0, token_count, chunk_size)
    )
    executed_token_slots = active_chunk_rows * chunk_size
    valid_token_total = sum(per_request_tokens)
    padding_token_slots = executed_token_slots - valid_token_total
    # Latent fusion still processes the complete masked [chunk, batch] layout.
    fusion_token_slots = batch_size * chunks * chunk_size
    layers = config.n_layers
    if exchange_interval > layers:
        raise ValueError("exchange_interval cannot exceed model layer count")
    pice_exchange_count = (
        (layers + exchange_interval - 1) // exchange_interval
        if exchange_interval > 0 else 0
    )
    width = config.d_model
    heads = config.n_heads
    head_dim = width // heads
    local_pair_positions = active_chunk_rows * heads * chunk_size * chunk_size
    dense_pair_positions = heads * sum(count * count for count in per_request_tokens)
    is_moe = config.ffn_type == "moe"
    ffn_multiplier = 1 if not is_moe else config.moe_top_k
    # Dense FFN computes padded positions too; MoE dispatch masks invalid tokens.
    ffn_active_tokens = executed_token_slots if not is_moe else valid_token_total
    ffn_macs = (
        layers * ffn_active_tokens * 3 * width * config.d_ff * ffn_multiplier
    )
    kv_width = config.n_kv_heads * head_dim
    attention_projection_macs = (
        executed_token_slots * layers
        * (2 * width * width + 2 * width * kv_width)
    )
    attention_score_value_macs = (
        2 * layers * active_chunk_rows * chunk_size * chunk_size * width
    )
    router_macs = (
        layers * valid_token_total * width * config.moe_num_experts
        if is_moe else 0
    )
    chunk_latent_tokens = chunks * chunk_latent_count
    local_chunk_fusion_pairs = heads * chunk_latent_count * fusion_token_slots
    local_chunk_fusion_projection_macs = (
        2 * batch_size * chunks * chunk_latent_count * width * width
        + 2 * fusion_token_slots * width * width
    )
    local_chunk_fusion_score_value_macs = (
        2 * chunk_latent_count * fusion_token_slots * width
    )
    local_chunk_fusion_macs = (
        local_chunk_fusion_projection_macs + local_chunk_fusion_score_value_macs
    )
    global_fusion_pairs = batch_size * heads * latent_count * chunk_latent_tokens
    global_fusion_projection_macs = (
        batch_size * (2 * latent_count + 2 * chunk_latent_tokens) * width * width
    )
    global_fusion_score_value_macs = (
        2 * batch_size * latent_count * chunk_latent_tokens * width
    )
    reasoning_cross_pairs = target_batch_size * layers * heads * target_tokens * latent_count
    if getattr(config, "enable_lcsi", False):
        reasoning_lcsi_projection_macs = (
            target_batch_size * layers * (2 * target_tokens + 2 * latent_count) * width * width
        )
        reasoning_lcsi_score_value_macs = (
            2 * target_batch_size * layers * target_tokens * latent_count * width
        )
    else:
        reasoning_lcsi_projection_macs = 0
        reasoning_lcsi_score_value_macs = 0
    global_fusion_macs = global_fusion_projection_macs + global_fusion_score_value_macs
    reasoning_lcsi_macs = reasoning_lcsi_projection_macs + reasoning_lcsi_score_value_macs
    local_encoder_macs = attention_score_value_macs + attention_projection_macs + ffn_macs + router_macs

    # PICE reads K request-local latents from every chunk at every Transformer
    # layer, re-compresses each chunk at each exchange boundary, and reduces
    # M * chunk_latent_count vectors into K global latents at each boundary.
    pice_reader_projection_macs = (
        layers * (
            2 * executed_token_slots * width * width
            + 2 * batch_size * chunks * latent_count * width * width
        )
    ) if exchange_interval > 0 else 0
    pice_reader_score_value_macs = (
        2 * layers * executed_token_slots * latent_count * width
    ) if exchange_interval > 0 else 0
    # The current PICE path recompresses each chunk to chunk_latent_count
    # local latents at every boundary, then reduces all M*Kc vectors globally.
    pice_chunk_fusion_macs = (
        local_chunk_fusion_macs * pice_exchange_count
    ) if exchange_interval > 0 else 0
    pice_reducer_projection_macs = (
        pice_exchange_count * batch_size * (
            2 * latent_count * width * width
            + 2 * chunk_latent_tokens * width * width
        )
    ) if exchange_interval > 0 else 0
    pice_reducer_score_value_macs = (
        pice_exchange_count * 2 * batch_size
        * latent_count * chunk_latent_tokens * width
    ) if exchange_interval > 0 else 0
    pice_reader_macs = pice_reader_projection_macs + pice_reader_score_value_macs
    pice_reducer_macs = pice_reducer_projection_macs + pice_reducer_score_value_macs
    pice_exchange_macs = pice_reader_macs + pice_reducer_macs
    pice_total_macs = (
        local_encoder_macs + pice_chunk_fusion_macs
        + pice_exchange_macs + reasoning_lcsi_macs
    ) if exchange_interval > 0 else 0
    baseline_total_macs = (
        local_encoder_macs + local_chunk_fusion_macs
        + global_fusion_macs + reasoning_lcsi_macs
    )
    effective_local_chunk_fusion_macs = 0 if exchange_interval > 0 else local_chunk_fusion_macs
    effective_global_fusion_macs = 0 if exchange_interval > 0 else global_fusion_macs
    return {
        "schema": "adgi-full-context-cost-estimate-v1",
        "batch_size": batch_size,
        "target_batch_size": target_batch_size,
        "token_count": token_count,
        "chunk_size": chunk_size,
        "chunk_count": chunks,
        "layer_count": layers,
        "token_layer_evaluations": valid_token_total * layers,
        "active_chunk_rows_per_pass": active_chunk_rows,
        "executed_token_slots_per_layer": executed_token_slots,
        "padding_token_slots_per_layer": padding_token_slots,
        "local_fusion_token_slots": fusion_token_slots,
        "request_token_counts": per_request_tokens,
        "local_attention_score_positions_per_layer": local_pair_positions,
        "dense_attention_score_positions_per_layer": dense_pair_positions,
        "local_to_dense_attention_ratio": (
            local_pair_positions / dense_pair_positions if dense_pair_positions else 0.0
        ),
        "attention_pair_reduction_factor": (
            dense_pair_positions / local_pair_positions if local_pair_positions else None
        ),
        "local_chunk_fusion_score_positions": (
            0 if exchange_interval > 0 else local_chunk_fusion_pairs
        ),
        "global_latent_fusion_score_positions": (
            0 if exchange_interval > 0 else global_fusion_pairs
        ),
        "pice_reader_score_positions": (
            layers * heads * executed_token_slots * latent_count
            if exchange_interval > 0 else 0
        ),
        "pice_reducer_score_positions": (
            pice_exchange_count * batch_size * heads * latent_count * chunks
            if exchange_interval > 0 else 0
        ),
        "reasoning_cross_attention_score_positions": reasoning_cross_pairs,
        "exchange_interval": exchange_interval,
        "pice_exchange_count": pice_exchange_count,
        "estimated_attention_score_value_macs": attention_score_value_macs,
        "estimated_attention_projection_macs": attention_projection_macs,
        "estimated_swiglu_ffn_macs": ffn_macs,
        "estimated_moe_router_macs": router_macs,
        "estimated_local_chunk_fusion_projection_macs": (
            0 if exchange_interval > 0 else local_chunk_fusion_projection_macs
        ),
        "estimated_local_chunk_fusion_score_value_macs": (
            0 if exchange_interval > 0 else local_chunk_fusion_score_value_macs
        ),
        "estimated_local_chunk_fusion_macs": effective_local_chunk_fusion_macs,
        "estimated_global_latent_fusion_projection_macs": (
            0 if exchange_interval > 0 else global_fusion_projection_macs
        ),
        "estimated_global_latent_fusion_score_value_macs": (
            0 if exchange_interval > 0 else global_fusion_score_value_macs
        ),
        "estimated_global_latent_fusion_macs": effective_global_fusion_macs,
        "estimated_pice_reader_projection_macs": pice_reader_projection_macs,
        "estimated_pice_reader_score_value_macs": pice_reader_score_value_macs,
        "estimated_pice_reader_macs": pice_reader_macs,
        "estimated_pice_chunk_fusion_macs": pice_chunk_fusion_macs,
        "estimated_pice_reducer_projection_macs": pice_reducer_projection_macs,
        "estimated_pice_reducer_score_value_macs": pice_reducer_score_value_macs,
        "estimated_pice_reducer_macs": pice_reducer_macs,
        "estimated_pice_exchange_macs": pice_exchange_macs,
        "estimated_pice_total_included_macs": pice_total_macs,
        "estimated_reasoning_lcsi_projection_macs": reasoning_lcsi_projection_macs,
        "estimated_reasoning_lcsi_score_value_macs": reasoning_lcsi_score_value_macs,
        "estimated_reasoning_lcsi_macs": reasoning_lcsi_macs,
        "estimated_core_transformer_macs": (
            attention_score_value_macs + attention_projection_macs + ffn_macs
        ),
        "estimated_context_encoder_macs": local_encoder_macs,
        "estimated_total_included_macs": (
            pice_total_macs if exchange_interval > 0 else baseline_total_macs
        ),
        "ffn_active_expert_factor": ffn_multiplier,
        "mac_estimate_scope": (
            "Includes Q/K/V/O linear projections, attention QK^T and probability-value products, "
            "and SwiGLU or top-k expert gate/up/down maps plus MoE router linear maps. "
            "Excludes embeddings, norms, residual/activation elementwise ops, LM head, "
            "optimizer, communication, kernel overhead and memory traffic. Not a latency estimate."
        ),
        "important_boundary": (
            "Chunking reduces quadratic self-attention interactions; it does not remove "
            "the O(batch * layers * tokens * d_model * d_ff) feed-forward work."
        ),
    }


def context_latent_count(computer: FullContextComputer) -> int:
    return int(computer.latent_queries.shape[1])


def compute_manifest_context(
    manifest: dict[str, Any],
    *,
    tokenizer: Any,
    computer: FullContextComputer,
    device: torch.device | str | None = None,
    context_window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
    output_reserve_tokens: int = 8192,
    _pretokenized_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Verify, budget, tokenize and compute every token from a lossless request manifest.

    The manifest must contain the exact canonical serialized request (system,
    history, user, retrieval, tool framing/content). The token budget is checked
    from the one tokenizer result before any Transformer chunk executes.

    Tokenization is performed over the reconstructed complete request, not
    independently per chunk, so subword merges cannot change at chunk edges.
    The resulting token stream is then partitioned only by FullContextComputer.
    """
    raw = verify_context_manifest(manifest)
    text = raw.decode("utf-8", errors="strict")
    model = computer.model
    model_vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    tokenizer_vocab_size = getattr(tokenizer, "vocab_size", None)
    if (
        isinstance(model_vocab_size, bool) or not isinstance(model_vocab_size, int)
        or isinstance(tokenizer_vocab_size, bool) or not isinstance(tokenizer_vocab_size, int)
        or tokenizer_vocab_size != model_vocab_size
    ):
        raise ValueError("tokenizer vocabulary does not match model vocabulary")
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("tokenizer must provide encode(text, add_bos=False, add_eos=False)")
    encoded = (
        encode(text, add_bos=False, add_eos=False)
        if _pretokenized_ids is None else _pretokenized_ids
    )
    token_ids = torch.as_tensor(encoded, dtype=torch.long)
    if token_ids.ndim != 1 or token_ids.numel() <= 0:
        raise ValueError("tokenizer must produce a non-empty one-dimensional token sequence")
    if token_ids.min().item() < 0 or token_ids.max().item() >= model_vocab_size:
        raise ValueError("tokenizer produced token IDs outside the model vocabulary")
    budget = calculate_context_budget_from_token_count(
        int(token_ids.numel()),
        window_tokens=context_window_tokens,
        output_reserve_tokens=output_reserve_tokens,
    )
    if device is None:
        device = model.token_embedding.weight.device
    token_ids = token_ids.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(token_ids, dtype=torch.bool)
    result = computer(token_ids, attention_mask=attention_mask)
    processed = int(result["processed_tokens"][0].item())
    if processed != token_ids.shape[1]:
        raise RuntimeError("full-context computation did not process every token")
    result.update({
        "compute_estimate": estimate_full_context_compute(
            model.config, token_count=int(token_ids.shape[1]),
            chunk_size=computer.chunk_size, batch_size=int(token_ids.shape[0]),
            latent_count=int(context_latent_count(computer)),
            chunk_latent_count=int(computer.chunk_latent_count),
            exchange_interval=int(computer.exchange_interval),
        ),
        "context_compute_schema": "adgi-full-context-request-v1",
        "source_byte_length": len(raw),
        "source_sha256": manifest["source_sha256"],
        "token_count": int(token_ids.shape[1]),
        "context_window_tokens": budget.window_tokens,
        "output_reserve_tokens": budget.output_reserve_tokens,
        "total_reserved_tokens": budget.total_reserved_tokens,
        "remaining_prompt_tokens": budget.remaining_prompt_tokens,
        "all_tokens_processed": True,
    })
    return result


def forward_with_manifest_context(
    manifest: dict[str, Any],
    *,
    tokenizer: Any,
    computer: FullContextComputer,
    input_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    context_window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
    output_reserve_tokens: int = 8192,
) -> dict[str, Any]:
    """Training/evaluation forward that conditions target tokens on the full request.

    The model's target-side loss already includes any target-token MoE balance
    term. This helper adds the separately computed context-side MoE auxiliary
    loss exactly once when a supervised loss is present.
    """
    model = computer.model
    if input_ids.device != model.token_embedding.weight.device:
        raise ValueError("input_ids must be on the model device")
    if labels is not None and labels.device != input_ids.device:
        raise ValueError("labels must be on the input device")
    if attention_mask is not None and attention_mask.device != input_ids.device:
        raise ValueError("attention_mask must be on the input device")
    context = compute_manifest_context(
        manifest, tokenizer=tokenizer, computer=computer, device=input_ids.device,
        context_window_tokens=context_window_tokens,
        output_reserve_tokens=output_reserve_tokens,
    )
    context_vectors = context["cognitive_state_vectors"]
    context_mask = context["cognitive_state_mask"]
    target_batch = input_ids.shape[0]
    if context_vectors.shape[0] == 1 and target_batch > 1:
        context_vectors = context_vectors.expand(target_batch, -1, -1)
        context_mask = context_mask.expand(target_batch, -1)
    elif context_vectors.shape[0] != target_batch:
        raise ValueError("full-context latent batch must be one or match target batch size")
    output = model(
        input_ids,
        labels=labels,
        attention_mask=attention_mask,
        cognitive_state_vectors=context_vectors,
        cognitive_state_mask=context_mask,
        cognitive_state_mode="cross_attention",
    )
    output["context_moe_aux_loss"] = context["moe_aux_loss"]
    output["context_moe_router_stats_by_microbatch"] = context["moe_router_stats_by_microbatch"]
    if "loss" in output:
        output["target_loss"] = output["loss"]
        output["loss"] = output["loss"] + context["moe_aux_loss"]
    output["context_compute_estimate"] = estimate_full_context_compute(
        model.config, token_count=context["token_count"],
        chunk_size=computer.chunk_size, batch_size=int(context["cognitive_state_vectors"].shape[0]),
        target_batch_size=int(input_ids.shape[0]),
        latent_count=int(context["cognitive_state_vectors"].shape[1]),
        chunk_latent_count=int(computer.chunk_latent_count),
        exchange_interval=int(computer.exchange_interval),
        target_tokens=int(input_ids.shape[1]),
    )
    output["context_source_sha256"] = context["source_sha256"]
    output["context_token_count"] = context["token_count"]
    output["context_processed_tokens"] = context["processed_tokens"]
    output["context_processed_chunks"] = context["processed_chunks"]
    return output


def generate_with_manifest_context(
    manifest: dict[str, Any],
    *,
    tokenizer: Any,
    computer: FullContextComputer,
    prompt_input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    context_window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
) -> dict[str, Any]:
    """Run normal Native Transformer generation conditioned on the full request.

    A single verified request context may condition multiple prompt rows. The
    same latent memory is expanded across those rows without recomputing the
    expensive full-context encoder; incompatible batch dimensions fail closed.
    """
    model = computer.model
    if not callable(getattr(model, "generate", None)):
        raise TypeError("context model must provide generate()")
    if not isinstance(prompt_input_ids, torch.Tensor) or prompt_input_ids.ndim != 2:
        raise ValueError("prompt_input_ids must be a [batch, sequence] tensor")
    if prompt_input_ids.device != model.token_embedding.weight.device:
        raise ValueError("prompt_input_ids must be on the model device")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")

    # The manifest is the canonical complete request serialization. Require
    # every generation row to be that exact token stream; otherwise the
    # admission check would cover different input from model.generate().
    raw = verify_context_manifest(manifest)
    request_text = raw.decode("utf-8", errors="strict")
    request_token_ids = torch.as_tensor(
        tokenizer.encode(request_text, add_bos=False, add_eos=False),
        dtype=torch.long, device=prompt_input_ids.device,
    )
    if request_token_ids.ndim != 1 or request_token_ids.numel() <= 0:
        raise ValueError("tokenizer must produce a non-empty one-dimensional request")
    if prompt_input_ids.shape[1] != request_token_ids.numel() or not torch.equal(
        prompt_input_ids,
        request_token_ids.unsqueeze(0).expand(prompt_input_ids.shape[0], -1),
    ):
        raise ValueError(
            "every prompt_input_ids row must equal the canonical manifest tokenization"
        )
    calculate_context_budget_from_token_count(
        int(request_token_ids.numel()),
        window_tokens=context_window_tokens,
        output_reserve_tokens=max_new_tokens,
    )
    module_modes = [(module, module.training) for module in computer.modules()]
    try:
        # Generation is an inference operation even if the caller's model is
        # currently in training mode. Preserve mixed submodule modes exactly.
        for module, _ in module_modes:
            module.training = False
        with torch.inference_mode():
            context = compute_manifest_context(
                manifest, tokenizer=tokenizer, computer=computer,
                device=prompt_input_ids.device,
                context_window_tokens=context_window_tokens,
                output_reserve_tokens=max_new_tokens,
                _pretokenized_ids=request_token_ids,
            )
            context_vectors = context["cognitive_state_vectors"]
            context_mask = context["cognitive_state_mask"]
            prompt_batch = prompt_input_ids.shape[0]
            if context_vectors.shape[0] == 1 and prompt_batch > 1:
                context_vectors = context_vectors.expand(prompt_batch, -1, -1)
                context_mask = context_mask.expand(prompt_batch, -1)
            elif context_vectors.shape[0] != prompt_batch:
                raise ValueError(
                    "full-context latent batch must be one or match prompt batch size"
                )
            generated = model.generate(
                prompt_input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                cognitive_state_vectors=context_vectors,
                cognitive_state_mask=context_mask,
                cognitive_state_mode="cross_attention",
            )
    finally:
        for module, was_training in module_modes:
            module.train(was_training)
    cost_estimate = estimate_full_context_compute(
        model.config, token_count=context["token_count"],
        chunk_size=computer.chunk_size, batch_size=int(context["cognitive_state_vectors"].shape[0]),
        target_batch_size=int(prompt_input_ids.shape[0]),
        latent_count=int(context["cognitive_state_vectors"].shape[1]),
        chunk_latent_count=int(computer.chunk_latent_count),
        exchange_interval=int(computer.exchange_interval),
        target_tokens=int(prompt_input_ids.shape[1]) + max_new_tokens,
    )
    return {
        "generated_ids": generated,
        "compute_estimate": cost_estimate,
        "context_compute_schema": context["context_compute_schema"],
        "source_byte_length": context["source_byte_length"],
        "source_sha256": context["source_sha256"],
        "token_count": context["token_count"],
        "processed_tokens": context["processed_tokens"],
        "processed_chunks": context["processed_chunks"],
        "all_tokens_processed": context["all_tokens_processed"],
        "cognitive_state_vectors": context_vectors,
        "cognitive_state_mask": context_mask,
    }
