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
from .causal_memory_runtime import CausalMemoryRuntime, CausalMemoryState


class LongContextCausalTrainer(nn.Module):
    """Run every token through a shared decoder with bounded causal chunk memory.

    The first implementation accepts unpadded contiguous token streams. Chunk
    boundaries preserve the global next-token shift: the last logit in chunk i
    predicts the first token of chunk i+1. Every target position 1..T-1 is
    scored exactly once; the final input token has no target.
    """

    objective_id = "LONG_CONTEXT_CAUSAL_LM_V2"
    MEMORY_AUX_LOSS_COEFFICIENT = 0.05

    def __init__(
        self,
        model: nn.Module,
        *,
        chunk_size: int = 1024,
        memory_slots: int = 16,
        chunk_latent_count: int = 4,
        activation_checkpointing: bool = False,
        gradient_horizon_chunks: int | None = None,
        memory_backend: str = "latent_reducer",
        causal_retrieval_slots: int = 8,
        causal_temporal_decay: float = 1e-4,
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
        if memory_backend not in ("latent_reducer", "causal_retrieval"):
            raise ValueError("memory_backend must be 'latent_reducer' or 'causal_retrieval'")
        if isinstance(causal_retrieval_slots, bool) or not isinstance(causal_retrieval_slots, int) or causal_retrieval_slots <= 0:
            raise ValueError("causal_retrieval_slots must be a positive integer")
        if not isinstance(activation_checkpointing, bool):
            raise TypeError("activation_checkpointing must be a boolean")
        if gradient_horizon_chunks is not None and (
            isinstance(gradient_horizon_chunks, bool)
            or not isinstance(gradient_horizon_chunks, int)
            or gradient_horizon_chunks <= 0
        ):
            raise ValueError("gradient_horizon_chunks must be a positive integer or None")
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_latent_count = chunk_latent_count
        self.activation_checkpointing = activation_checkpointing
        self.gradient_horizon_chunks = gradient_horizon_chunks
        self.memory_backend = memory_backend
        self.memory_slots = memory_slots
        self.causal_retrieval_slots = causal_retrieval_slots
        self.causal_temporal_decay = float(causal_temporal_decay)
        if memory_backend == "latent_reducer":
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
            self.causal_memory_runtime = None
        else:
            self.register_parameter("chunk_queries", None)
            self.chunk_compressor = None
            self.chunk_norm = None
            self.memory_reducer = None
            self.causal_memory_runtime = CausalMemoryRuntime(
                model.config.d_model,
                model.config.n_heads,
                capacity=memory_slots,
                retrieval_slots=causal_retrieval_slots,
                temporal_decay=causal_temporal_decay,
            )
        # Trainer-owned compressor/reducer parameters must follow the wrapped
        # model's device and dtype; otherwise CUDA/half-precision training
        # would fail at the first chunk summary.
        self.to(
            device=model.token_embedding.weight.device,
            dtype=model.token_embedding.weight.dtype,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        return_chunk_logits: bool = False,
        position_offset: int = 0,
        initial_memory_state: torch.Tensor | CausalMemoryState | None = None,
        materialize_final_memory: bool = False,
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
        if target_mask is not None:
            if target_mask.shape != input_ids.shape or target_mask.device != input_ids.device:
                raise ValueError("target_mask must match input_ids and device")
            if input_ids.shape[0] != 1:
                raise ValueError("target_mask v1 requires batch size one")
            if target_mask.dtype != torch.bool:
                if not torch.all((target_mask == 0) | (target_mask == 1)).item():
                    raise ValueError("target_mask must contain only boolean/0/1 values")
                target_mask = target_mask.to(dtype=torch.bool)
            if not torch.any(target_mask[:, 1:]).item():
                raise ValueError("target_mask must select at least one next-token target")
        if isinstance(position_offset, bool) or not isinstance(position_offset, int) or position_offset < 0:
            raise ValueError("position_offset must be a non-negative integer")
        if not isinstance(materialize_final_memory, bool):
            raise TypeError("materialize_final_memory must be a boolean")
        total_tokens = input_ids.shape[1]
        position_capacity = (
            getattr(self.model.config, "max_position_embeddings", None)
            or self.model.config.max_seq_len
        )
        if position_offset + total_tokens - 1 > position_capacity:
            raise ValueError("global token positions exceed configured max_position_embeddings")
        if input_ids.numel() and (
            input_ids.min().item() < 0 or input_ids.max().item() >= self.model.config.vocab_size
        ):
            raise ValueError("token ID outside model vocabulary")

        memory = None
        causal_memory_state = None
        if self.memory_backend == "causal_retrieval":
            if initial_memory_state is not None and not isinstance(initial_memory_state, CausalMemoryState):
                raise TypeError("causal_retrieval initial_memory_state must be CausalMemoryState")
            causal_memory_state = initial_memory_state or self.causal_memory_runtime.empty_state(
                input_ids.shape[0],
                device=input_ids.device,
                dtype=self.model.token_embedding.weight.dtype,
            )
        else:
            if initial_memory_state is not None and not isinstance(initial_memory_state, torch.Tensor):
                raise TypeError("latent_reducer initial_memory_state must be a tensor")
            memory = initial_memory_state
        loss_numerator = None
        target_count = 0
        chunk_target_counts: list[int] = []
        chunk_ranges: list[tuple[int, int]] = []
        chunk_hidden_checksums: list[torch.Tensor] = []
        chunk_target_ranges: list[tuple[int, int]] = []
        chunk_logits: list[torch.Tensor] = []
        target_coverage = torch.zeros(
            total_tokens - 1, dtype=torch.int16, device=input_ids.device,
        )
        expected_target_mask = (
            target_mask[:, 1:][0]
            if target_mask is not None
            else torch.ones(total_tokens - 1, dtype=torch.bool, device=input_ids.device)
        )
        memory_updates = 0
        memory_aux_numerator = None
        memory_aux_chunks = 0
        moe_aux_numerator = None
        moe_aux_chunks = 0

        # Only predictor positions [0, T-1) enter the decoder. The final
        # token is a target label; it is not needlessly run as a predictor.
        for chunk_index, start in enumerate(range(0, total_tokens - 1, self.chunk_size)):
            if self.gradient_horizon_chunks is not None and chunk_index % self.gradient_horizon_chunks == 0:
                # Preserve recurrent values while bounding gradient history.
                if memory is not None:
                    memory = memory.detach()
                if causal_memory_state is not None:
                    causal_memory_state = CausalMemoryState(
                        keys=causal_memory_state.keys.detach(),
                        values=causal_memory_state.values.detach(),
                        importance=causal_memory_state.importance.detach(),
                        timestamps=causal_memory_state.timestamps,
                        memory_ids=causal_memory_state.memory_ids,
                        parent_memory_ids=causal_memory_state.parent_memory_ids,
                        next_memory_id=causal_memory_state.next_memory_id,
                    )
            end = min(start + self.chunk_size, total_tokens - 1)
            chunk_ids = input_ids[:, start:end]
            global_start = position_offset + start
            global_end = position_offset + end
            positions = torch.arange(global_start, global_end, device=input_ids.device, dtype=torch.long)
            prior_memory = memory
            prior_memory_mask = None
            causal_memory_read = None
            if self.memory_backend == "causal_retrieval":
                query = self.model.token_embedding(chunk_ids).mean(dim=1)
                causal_memory_read = self.causal_memory_runtime.retrieve(
                    query, causal_memory_state, current_position=global_start,
                )
                if causal_memory_read.values.shape[1] > 0:
                    prior_memory = causal_memory_read.values
                    prior_memory_mask = causal_memory_read.mask
                else:
                    prior_memory = None

            def _forward_chunk(
                ids: torch.Tensor,
                prior_memory: torch.Tensor | None,
                prior_mask: torch.Tensor | None,
                position_ids: torch.Tensor = positions,
            ):
                model_kwargs: dict[str, Any] = {
                    "position_ids": position_ids,
                    "return_hidden_states": True,
                    "compute_logits": True,
                }
                if prior_memory is not None:
                    model_kwargs.update(
                        cognitive_state_vectors=prior_memory,
                        cognitive_state_mask=(
                            prior_mask if prior_mask is not None else torch.ones(
                                prior_memory.shape[:2], device=prior_memory.device, dtype=torch.bool,
                            )
                        ),
                        cognitive_state_mode="cross_attention",
                    )
                output = self.model(ids, **model_kwargs)
                aux_value = output.get("moe_aux_loss")
                if aux_value is None:
                    aux_value = output["logits"].new_zeros(())
                return output["logits"], output["hidden_states"], aux_value

            use_checkpoint = (
                self.activation_checkpointing and self.training and torch.is_grad_enabled()
            )
            if use_checkpoint:
                from torch.utils.checkpoint import checkpoint
                if prior_memory is None:
                    logits, hidden, aux = checkpoint(
                        lambda ids, forward_chunk=_forward_chunk: forward_chunk(ids, None, None),
                        chunk_ids,
                        use_reentrant=False,
                    )
                else:
                    logits, hidden, aux = checkpoint(
                        _forward_chunk,
                        chunk_ids,
                        prior_memory,
                        prior_memory_mask,
                        use_reentrant=False,
                    )
            else:
                logits, hidden, aux = _forward_chunk(
                    chunk_ids, prior_memory, prior_memory_mask,
                )
            chunk_hidden_checksums.append(hidden.detach().float().sum())

            # Global shift: input[t] predicts input[t+1], including the
            # cross-chunk boundary target at position end.
            count = end - start
            if count > 0:
                targets = input_ids[:, start + 1:end + 1]
                selected = (
                    target_mask[:, start + 1:end + 1]
                    if target_mask is not None
                    else torch.ones_like(targets, dtype=torch.bool)
                )
                token_losses = F.cross_entropy(
                    logits[:, :count, :].contiguous().view(-1, logits.shape[-1]),
                    targets.contiguous().view(-1),
                    reduction="none",
                )
                selected_flat = selected.contiguous().view(-1)
                selected_count = int(selected_flat.sum().item())
                if selected_count:
                    token_loss = token_losses[selected_flat].sum()
                    loss_numerator = token_loss if loss_numerator is None else loss_numerator + token_loss
                    target_count += selected_count
                    target_coverage[start:end] += selected[0].to(dtype=torch.int16)
                chunk_target_counts.append(selected_count)
            else:
                chunk_target_counts.append(0)
            chunk_ranges.append((global_start, global_end))
            chunk_target_ranges.append((global_start + 1, global_end + 1))
            if return_chunk_logits:
                chunk_logits.append(logits[:, :count, :])

            if self.model.config.ffn_type == "moe":
                weighted = aux * max(chunk_target_counts[-1], 1)
                moe_aux_numerator = weighted if moe_aux_numerator is None else moe_aux_numerator + weighted
                moe_aux_chunks += max(chunk_target_counts[-1], 1)

            # This chunk's memory is deliberately not passed into its own
            # forward. It becomes readable only by the next chunk.
            # The final predictor chunk has no successor, so its summary is
            # never materialized. Every memory update is consumed by a later
            # chunk and can therefore receive a meaningful training gradient.
            if end < total_tokens - 1 or materialize_final_memory:
                if self.memory_backend == "causal_retrieval":
                    parent_ids = None
                    if causal_memory_read is not None and causal_memory_read.memory_ids.shape[1]:
                        parent_ids = torch.where(
                            causal_memory_read.mask,
                            causal_memory_read.memory_ids,
                            torch.full_like(causal_memory_read.memory_ids, -1),
                        )
                    causal_memory_state = self.causal_memory_runtime.write(
                        hidden,
                        causal_memory_state,
                        position_start=global_start,
                        position_end=global_end,
                        parent_memory_ids=parent_ids,
                    )
                    # A one-chunk TBPTT window detaches recurrent state before
                    # the next chunk can consume it. Train the memory writer
                    # locally as a causal compression objective so horizon=1
                    # does not leave its parameters without a gradient path.
                    target_summary = hidden.detach().float().mean(dim=1)
                    value_prediction = causal_memory_state.values[:, -1, :].float()
                    key_prediction = causal_memory_state.keys[:, -1, :].float()
                    importance_prediction = causal_memory_state.importance[:, -1].float()
                    causal_aux = (
                        F.mse_loss(value_prediction, target_summary)
                        + F.mse_loss(
                            key_prediction,
                            F.normalize(target_summary, dim=-1),
                        )
                        + F.mse_loss(
                            importance_prediction,
                            torch.full_like(importance_prediction, 0.5),
                        )
                    )
                    memory_aux_numerator = (
                        causal_aux if memory_aux_numerator is None
                        else memory_aux_numerator + causal_aux
                    )
                    memory_aux_chunks += 1
                else:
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
                    # Local compression consistency gives the writer/reducer
                    # a trainable signal even when TBPTT=1 detaches state at
                    # every inter-chunk boundary.
                    target_summary = hidden.detach().float().mean(dim=1)
                    memory_summary = memory.float().mean(dim=1)
                    latent_aux = F.mse_loss(memory_summary, target_summary)
                    memory_aux_numerator = (
                        latent_aux if memory_aux_numerator is None
                        else memory_aux_numerator + latent_aux
                    )
                    memory_aux_chunks += 1
                memory_updates += 1

        if target_count <= 0:
            lm_loss = input_ids.new_zeros((), dtype=torch.float32)
        elif loss_numerator is None:
            raise RuntimeError("selected target count is positive but no language-model loss was accumulated")
        else:
            lm_loss = loss_numerator / target_count
        moe_aux_loss = (
            moe_aux_numerator / max(moe_aux_chunks, 1)
            if moe_aux_numerator is not None else lm_loss.new_zeros(())
        )
        memory_aux_loss = (
            memory_aux_numerator / max(memory_aux_chunks, 1)
            if memory_aux_numerator is not None else lm_loss.new_zeros(())
        )
        result = {
            "loss": (
                lm_loss
                + moe_aux_loss * getattr(self.model.config, "moe_aux_loss_coefficient", 0.0)
                + memory_aux_loss * self.MEMORY_AUX_LOSS_COEFFICIENT
            ),
            "lm_loss": lm_loss,
            "moe_aux_loss": moe_aux_loss,
            "memory_aux_loss": memory_aux_loss,
            "objective_id": self.objective_id,
            "source_tokens": total_tokens * input_ids.shape[0],
            "processed_tokens": (total_tokens - 1) * input_ids.shape[0],
            "target_tokens": target_count,
            "target_coverage": target_coverage,
            "target_coverage_count": int(target_coverage.sum().item()),
            "target_coverage_exactly_once": bool(torch.equal(target_coverage.to(torch.bool), expected_target_mask)),
            "chunk_ranges": chunk_ranges,
            "chunk_target_ranges": chunk_target_ranges,
            "chunk_hidden_checksums": torch.stack(chunk_hidden_checksums),
            "chunk_target_counts": chunk_target_counts,
            "memory_state": memory if self.memory_backend == "latent_reducer" else causal_memory_state,
            "memory_backend": self.memory_backend,
            "memory_updates": memory_updates,
            "position_offset": position_offset,
            # Forward-only physical layer work. Backward may recompute chunk
            # forwards when activation checkpointing is enabled; throughput
            # measurements include that cost separately.
            "forward_token_layer_evaluations": (
                (total_tokens - 1) * input_ids.shape[0] * self.model.config.n_layers
            ),
            "executed_token_layer_evaluations": (
                (total_tokens - 1) * input_ids.shape[0] * self.model.config.n_layers
            ),
            "activation_checkpointing": self.activation_checkpointing,
            "gradient_mode": "TBPTT" if self.gradient_horizon_chunks is not None else "FULL_BPTT",
            "gradient_horizon_chunks": self.gradient_horizon_chunks,
            "direct_attention_span": self.chunk_size,
        }
        if return_chunk_logits:
            return_value = {
                **result,
                "chunk_logits": chunk_logits,
            }
            return return_value
        return result

    def backward_document(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Backpropagate one document with a bounded live graph under TBPTT.

        Each window contains at most gradient_horizon_chunks chunks. Its loss is
        normalized by the document-wide target count, backpropagated immediately,
        and its outgoing memory is detached at the next window boundary. Model
        gradients accumulate across windows and are applied by the caller once
        per document. FULL_BPTT intentionally retains the single-window path.
        """
        if self.gradient_horizon_chunks is None:
            result = self.forward(
                input_ids, attention_mask=attention_mask, target_mask=target_mask,
            )
            result["loss"].backward()
            result["backward_performed"] = True
            result["backward_strategy"] = "FULL_BPTT"
            result["streaming_backward_windows"] = 1
            return result

        if input_ids.ndim != 2 or input_ids.shape[0] <= 0 or input_ids.shape[1] < 2:
            raise ValueError("input_ids must be [batch, sequence] with at least two tokens")
        total_predictors = input_ids.shape[1] - 1
        if target_mask is not None:
            if target_mask.shape != input_ids.shape or target_mask.device != input_ids.device:
                raise ValueError("target_mask must match input_ids and device")
            if input_ids.shape[0] != 1:
                raise ValueError("target_mask v1 requires batch size one")
            if target_mask.dtype != torch.bool:
                if not torch.all((target_mask == 0) | (target_mask == 1)).item():
                    raise ValueError("target_mask must contain only boolean/0/1 values")
                target_mask = target_mask.to(dtype=torch.bool)
            expected_target_mask = target_mask[:, 1:][0]
            total_targets = int(expected_target_mask.sum().item())
        else:
            expected_target_mask = torch.ones(
                total_predictors, dtype=torch.bool, device=input_ids.device,
            )
            total_targets = total_predictors * input_ids.shape[0]
        if total_targets <= 0:
            raise ValueError("document must contain at least one selected next-token target")
        window_predictors = self.gradient_horizon_chunks * self.chunk_size
        coverage = torch.zeros(
            total_predictors, dtype=torch.int16, device=input_ids.device,
        )
        memory_state: torch.Tensor | CausalMemoryState | None = None
        weighted_loss = input_ids.new_zeros((), dtype=torch.float32)
        weighted_lm_loss = input_ids.new_zeros((), dtype=torch.float32)
        weighted_moe_aux_loss = input_ids.new_zeros((), dtype=torch.float32)
        weighted_memory_aux_loss = input_ids.new_zeros((), dtype=torch.float32)
        total_chunks = (total_predictors + self.chunk_size - 1) // self.chunk_size
        total_memory_updates = max(total_chunks - 1, 0)
        moe_coefficient = float(getattr(self.model.config, "moe_aux_loss_coefficient", 0.0))
        chunk_ranges: list[tuple[int, int]] = []
        chunk_target_ranges: list[tuple[int, int]] = []
        chunk_target_counts: list[int] = []
        memory_updates = 0
        forward_token_layer_evaluations = 0
        windows = 0

        for window_start in range(0, total_predictors, window_predictors):
            window_end = min(window_start + window_predictors, total_predictors)
            # One-token overlap: the last token in this window is the next
            # window's first predictor, but is scored only as this window's target.
            window_ids = input_ids[:, window_start:window_end + 1]
            window_mask = (
                attention_mask[:, window_start:window_end + 1]
                if attention_mask is not None else None
            )
            window_target_mask = (
                target_mask[:, window_start:window_end + 1]
                if target_mask is not None else None
            )
            result = self.forward(
                window_ids,
                attention_mask=window_mask,
                target_mask=window_target_mask,
                position_offset=window_start,
                initial_memory_state=memory_state,
                materialize_final_memory=window_end < total_predictors,
            )
            window_targets = result["target_tokens"]
            if not result["target_coverage_exactly_once"]:
                raise RuntimeError("TBPTT window target positions were not covered exactly once")
            target_scale = window_targets / total_targets
            memory_scale = (
                result["memory_updates"] / total_memory_updates
                if total_memory_updates else 0.0
            )
            # LM and MoE losses are token-weighted; memory consistency is
            # update-weighted. Weighting every component by target count makes
            # windowed TBPTT disagree with the equivalent single forward pass
            # whenever the final window has a different number of memory writes.
            window_objective = (
                result["lm_loss"] * target_scale
                + result["moe_aux_loss"] * (moe_coefficient * target_scale)
                + result["memory_aux_loss"] * (
                    self.MEMORY_AUX_LOSS_COEFFICIENT * memory_scale
                )
            )
            window_objective.backward()
            weighted_lm_loss = weighted_lm_loss + result["lm_loss"].detach().float() * target_scale
            weighted_moe_aux_loss = weighted_moe_aux_loss + result["moe_aux_loss"].detach().float() * target_scale
            weighted_memory_aux_loss = (
                weighted_memory_aux_loss
                + result["memory_aux_loss"].detach().float() * memory_scale
            )
            weighted_loss = (
                weighted_lm_loss
                + weighted_moe_aux_loss * moe_coefficient
                + weighted_memory_aux_loss * self.MEMORY_AUX_LOSS_COEFFICIENT
            )
            coverage[window_start:window_end] += result["target_coverage"]
            chunk_ranges.extend(result["chunk_ranges"])
            chunk_target_ranges.extend(result["chunk_target_ranges"])
            chunk_target_counts.extend(result["chunk_target_counts"])
            memory_updates += result["memory_updates"]
            forward_token_layer_evaluations += result["forward_token_layer_evaluations"]
            memory_state = result["memory_state"]
            windows += 1
            del result

        if isinstance(memory_state, torch.Tensor):
            memory_state = memory_state.detach()
        elif isinstance(memory_state, CausalMemoryState):
            memory_state = CausalMemoryState(
                keys=memory_state.keys.detach(),
                values=memory_state.values.detach(),
                importance=memory_state.importance.detach(),
                timestamps=memory_state.timestamps,
                memory_ids=memory_state.memory_ids,
                parent_memory_ids=memory_state.parent_memory_ids,
                next_memory_id=memory_state.next_memory_id,
            )

        return {
            "loss": weighted_loss,
            "lm_loss": weighted_lm_loss,
            "moe_aux_loss": weighted_moe_aux_loss,
            "memory_aux_loss": weighted_memory_aux_loss,
            "objective_id": self.objective_id,
            "source_tokens": input_ids.numel(),
            "processed_tokens": total_targets,
            "target_tokens": total_targets,
            "target_coverage": coverage,
            "target_coverage_count": int(coverage.sum().item()),
            "target_coverage_exactly_once": bool(torch.equal(coverage.to(torch.bool), expected_target_mask)),
            "chunk_ranges": chunk_ranges,
            "chunk_target_ranges": chunk_target_ranges,
            "chunk_target_counts": chunk_target_counts,
            "memory_state": memory_state,
            "memory_backend": self.memory_backend,
            "memory_updates": memory_updates,
            "forward_token_layer_evaluations": forward_token_layer_evaluations,
            "executed_token_layer_evaluations": forward_token_layer_evaluations,
            "activation_checkpointing": self.activation_checkpointing,
            "gradient_mode": "TBPTT",
            "gradient_horizon_chunks": self.gradient_horizon_chunks,
            "backward_strategy": "WINDOWED_TBPTT",
            "direct_attention_span": self.chunk_size,
            "backward_performed": True,
            "streaming_backward_windows": windows,
        }


# Dedicated checkpoint contract for this objective. The native model-only
# checkpoint schema cannot represent the trainer-owned compressor/reducer.
LONG_CONTEXT_CAUSAL_CHECKPOINT_SCHEMA = "adgi-long-context-causal-checkpoint-v3"


def _long_context_checkpoint_identity(
    trainer: LongContextCausalTrainer,
    *,
    tokenizer_fingerprint: str,
    data_manifest_sha256: str,
    optimizer_config: dict[str, Any] | None = None,
    tokenizer_metadata: dict[str, Any] | None = None,
    multi_round_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import hashlib
    import json

    if not isinstance(tokenizer_fingerprint, str) or not tokenizer_fingerprint.strip():
        raise ValueError("tokenizer_fingerprint must be a non-empty string")
    if (
        not isinstance(data_manifest_sha256, str)
        or len(data_manifest_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in data_manifest_sha256.lower())
    ):
        raise ValueError("data_manifest_sha256 must be a 64-character hexadecimal SHA-256")
    config = trainer.model.config.to_dict()
    metadata = tokenizer_metadata if tokenizer_metadata is not None else {}
    if not isinstance(metadata, dict):
        raise TypeError("tokenizer_metadata must be a dictionary")
    tokenizer_identity = {
        key: value for key, value in metadata.items()
        if key not in ("corpus", "adgi_training_identity")
    }
    metadata_bytes = json.dumps(
        tokenizer_identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    config_bytes = json.dumps(
        config, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    identity = {
        "objective_id": trainer.objective_id,
        "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "tokenizer_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "data_manifest_sha256": data_manifest_sha256.lower(),
        "chunk_size": trainer.chunk_size,
        "memory_slots": trainer.memory_slots,
        "chunk_latent_count": trainer.chunk_latent_count,
        "memory_backend": trainer.memory_backend,
        "causal_retrieval_slots": trainer.causal_retrieval_slots,
        "causal_temporal_decay": trainer.causal_temporal_decay,
        "activation_checkpointing": trainer.activation_checkpointing,
        "gradient_mode": "TBPTT" if trainer.gradient_horizon_chunks is not None else "FULL_BPTT",
        "gradient_horizon_chunks": trainer.gradient_horizon_chunks,
        "backward_strategy": "WINDOWED_TBPTT" if trainer.gradient_horizon_chunks is not None else "FULL_BPTT",
        "optimizer_config": optimizer_config,
    }
    if multi_round_metadata is not None:
        from .native_training import _validated_multi_round_metadata
        identity["multi_round"] = _validated_multi_round_metadata(multi_round_metadata)
    return identity


def save_long_context_causal_checkpoint(
    path: str,
    trainer: LongContextCausalTrainer,
    *,
    optimizer: torch.optim.Optimizer,
    tokenizer_fingerprint: str,
    data_manifest_sha256: str,
    global_step: int,
    tokenizer_metadata: dict[str, Any] | None = None,
    optimizer_config: dict[str, Any] | None = None,
    multi_round_metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically save model, causal-memory modules, optimizer and objective identity."""
    import os
    import tempfile
    from pathlib import Path

    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    payload = {
        "schema": LONG_CONTEXT_CAUSAL_CHECKPOINT_SCHEMA,
        "identity": _long_context_checkpoint_identity(
            trainer,
            tokenizer_fingerprint=tokenizer_fingerprint,
            data_manifest_sha256=data_manifest_sha256,
            optimizer_config=optimizer_config,
            tokenizer_metadata=tokenizer_metadata,
            multi_round_metadata=multi_round_metadata,
        ),
        "global_step": global_step,
        "metadata": {"tokenizer": tokenizer_metadata} if tokenizer_metadata is not None else {},
        # Includes the shared Transformer plus compressor and reducer parameters.
        "trainer_state": trainer.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_long_context_causal_checkpoint(
    path: str,
    trainer: LongContextCausalTrainer,
    *,
    optimizer: torch.optim.Optimizer,
    tokenizer_fingerprint: str,
    data_manifest_sha256: str,
    map_location: str | torch.device = "cpu",
    optimizer_config: dict[str, Any] | None = None,
    tokenizer_metadata: dict[str, Any] | None = None,
    expected_multi_round_metadata: dict[str, Any] | None = None,
    allow_multi_round_transition: bool = False,
) -> dict[str, Any]:
    """Restore only when every objective/config/data/tokenizer identity field matches exactly."""
    import hashlib
    import os
    from .native_training import _validated_multi_round_metadata

    if not isinstance(allow_multi_round_transition, bool):
        raise TypeError("allow_multi_round_transition must be a boolean")
    with open(path, "rb") as checkpoint_handle:
        before = os.fstat(checkpoint_handle.fileno())
        digest = hashlib.sha256()
        while True:
            chunk = checkpoint_handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after_digest = os.fstat(checkpoint_handle.fileno())
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after_digest, field) for field in stable_fields):
            raise ValueError("causal checkpoint changed while computing parent identity")
        checkpoint_file_sha256 = digest.hexdigest()
        checkpoint_handle.seek(0)
        payload = torch.load(checkpoint_handle, map_location=map_location, weights_only=True)
        after_load = os.fstat(checkpoint_handle.fileno())
        if any(getattr(before, field) != getattr(after_load, field) for field in stable_fields):
            raise ValueError("causal checkpoint changed while loading parent identity")
    if not isinstance(payload, dict) or payload.get("schema") != LONG_CONTEXT_CAUSAL_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported LONG_CONTEXT_CAUSAL_LM checkpoint schema")
    expected = _long_context_checkpoint_identity(
        trainer,
        tokenizer_fingerprint=tokenizer_fingerprint,
        data_manifest_sha256=data_manifest_sha256,
        optimizer_config=optimizer_config,
        tokenizer_metadata=tokenizer_metadata,
        multi_round_metadata=expected_multi_round_metadata,
    )
    saved_identity = payload.get("identity")
    if not isinstance(saved_identity, dict):
        raise ValueError("causal checkpoint identity is missing")
    saved_base = {key: value for key, value in saved_identity.items() if key != "multi_round"}
    expected_base = {key: value for key, value in expected.items() if key != "multi_round"}
    if saved_base != expected_base:
        raise ValueError("LONG_CONTEXT_CAUSAL_LM checkpoint identity mismatch")
    saved_round_raw = saved_identity.get("multi_round", {"round_aware": False})
    if not isinstance(saved_round_raw, dict):
        raise ValueError("causal checkpoint multi_round identity must be an object")
    if saved_round_raw.get("round_aware") is True or "schema" in saved_round_raw:
        saved_round = _validated_multi_round_metadata(saved_round_raw)
    elif set(saved_round_raw).issubset({"round_aware"}) and saved_round_raw.get("round_aware", False) is False:
        saved_round = {"round_aware": False}
    else:
        raise ValueError("causal checkpoint multi_round identity is malformed")
    expected_round = expected.get("multi_round", {"round_aware": False})
    if saved_round != expected_round:
        if not allow_multi_round_transition:
            raise ValueError("LONG_CONTEXT_CAUSAL_LM multi-round identity mismatch")
        if not isinstance(saved_round, dict) or not isinstance(expected_round, dict):
            raise ValueError("causal checkpoint multi-round metadata must be objects")
        if saved_round.get("round_aware") is not True or expected_round.get("round_aware") is not True:
            raise ValueError("cross-round transition requires round-aware parent and child checkpoints")
        if expected_round.get("round_index") != saved_round.get("round_index", 0) + 1:
            raise ValueError("cross-round transition must advance exactly one round")
        if expected_round.get("round_id") == saved_round.get("round_id"):
            raise ValueError("child round_id must differ from parent round_id")
        if expected_round.get("parent_round_id") != saved_round.get("round_id"):
            raise ValueError("child parent_round_id does not match checkpoint round_id")
        if expected_round.get("parent_checkpoint_sha256") != checkpoint_file_sha256:
            raise ValueError("parent checkpoint SHA-256 does not match supplied causal checkpoint")
        if not expected_round.get("prior_ledger_digest") or not expected_round.get("prior_extractions_ref"):
            raise ValueError("child round requires a pinned prior extraction ledger")
    state = payload.get("trainer_state")
    optimizer_state = payload.get("optimizer_state")
    global_step = payload.get("global_step")
    if not isinstance(state, dict) or not isinstance(optimizer_state, dict):
        raise ValueError("causal checkpoint is missing trainer or optimizer state")
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("causal checkpoint global_step is invalid")
    # Validate/load model and memory modules before restoring optimizer slots.
    trainer.load_state_dict(state, strict=True)
    optimizer.load_state_dict(optimizer_state)
    return {
        "global_step": global_step,
        "objective_id": trainer.objective_id,
        "identity": expected,
        "multi_round": expected_round,
        "checkpoint_sha256": checkpoint_file_sha256,
    }
