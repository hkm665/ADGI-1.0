"""Causal, importance-aware, time-decayed request-local memory.

This module is a differentiable memory primitive. It stores only summaries of
already-processed chunks, retrieves a bounded subset for a later chunk, and
records explicit parent memory IDs so the causal provenance graph is auditable.
It does not own model execution or silently persist state between requests.
"""
from __future__ import annotations

import sys

if __name__ == "__main__" and "--help" in sys.argv:
    print((__doc__ or "").strip())
    print("\nThis is a native library component, not a standalone CLI.")
    print("Install native support with: pip install 'adgi[native]'")
    raise SystemExit(0)

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CausalMemoryState:
    keys: torch.Tensor
    values: torch.Tensor
    importance: torch.Tensor
    timestamps: torch.Tensor
    memory_ids: torch.Tensor
    parent_memory_ids: torch.Tensor
    next_memory_id: torch.Tensor


@dataclass(frozen=True)
class CausalMemoryRead:
    values: torch.Tensor
    mask: torch.Tensor
    scores: torch.Tensor
    memory_ids: torch.Tensor
    parent_memory_ids: torch.Tensor


class CausalMemoryRuntime(nn.Module):
    """Bounded causal memory with learned importance and temporal retrieval.

    State is explicit and request-local. A caller must pass the returned state
    into the next call; separate requests therefore cannot share memory by
    accident. Positions use half-open chunk ranges [start, end).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        capacity: int = 64,
        retrieval_slots: int = 8,
        temporal_decay: float = 1e-4,
        importance_floor: float = 1e-4,
    ) -> None:
        super().__init__()
        for name, value in (
            ("d_model", d_model),
            ("n_heads", n_heads),
            ("capacity", capacity),
            ("retrieval_slots", retrieval_slots),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not isinstance(temporal_decay, (int, float)) or not torch.isfinite(torch.tensor(float(temporal_decay))) or temporal_decay < 0:
            raise ValueError("temporal_decay must be finite and non-negative")
        if not isinstance(importance_floor, (int, float)) or not 0 < importance_floor < 1:
            raise ValueError("importance_floor must be in (0, 1)")
        self.d_model = d_model
        self.capacity = capacity
        self.retrieval_slots = retrieval_slots
        self.temporal_decay = float(temporal_decay)
        self.importance_floor = float(importance_floor)

        self.summary_query = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.summary_query, mean=0.0, std=0.02)
        self.summary_attention = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=0.0,
        )
        self.summary_norm = nn.LayerNorm(d_model)
        self.key_projection = nn.Linear(d_model, d_model, bias=False)
        self.value_projection = nn.Linear(d_model, d_model, bias=False)
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.importance_projection = nn.Linear(d_model, 1)

    def empty_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> CausalMemoryState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not dtype.is_floating_point:
            raise ValueError("memory dtype must be floating point")
        return CausalMemoryState(
            keys=torch.empty(batch_size, 0, self.d_model, device=device, dtype=dtype),
            values=torch.empty(batch_size, 0, self.d_model, device=device, dtype=dtype),
            importance=torch.empty(batch_size, 0, device=device, dtype=dtype),
            timestamps=torch.empty(batch_size, 0, device=device, dtype=torch.long),
            memory_ids=torch.empty(batch_size, 0, device=device, dtype=torch.long),
            parent_memory_ids=torch.empty(
                batch_size, 0, self.retrieval_slots, device=device, dtype=torch.long,
            ),
            next_memory_id=torch.zeros(batch_size, device=device, dtype=torch.long),
        )

    def _validate_state(self, state: CausalMemoryState, batch_size: int, device, dtype) -> None:
        count = state.keys.shape[1]
        if state.keys.shape != (batch_size, count, self.d_model):
            raise ValueError("state.keys must be [batch, memory, d_model]")
        if state.values.shape != state.keys.shape:
            raise ValueError("state.values must match state.keys")
        if state.importance.shape != (batch_size, count):
            raise ValueError("state.importance must be [batch, memory]")
        if state.timestamps.shape != (batch_size, count):
            raise ValueError("state.timestamps must be [batch, memory]")
        if state.memory_ids.shape != (batch_size, count):
            raise ValueError("state.memory_ids must be [batch, memory]")
        if state.parent_memory_ids.shape != (batch_size, count, self.retrieval_slots):
            raise ValueError("state.parent_memory_ids has an incompatible shape")
        if state.next_memory_id.shape != (batch_size,):
            raise ValueError("state.next_memory_id must be [batch]")
        for name in ("keys", "values", "importance"):
            tensor = getattr(state, name)
            if tensor.device != device or tensor.dtype != dtype:
                raise ValueError(f"state.{name} must match query device and dtype")
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"state.{name} must be finite")
        for name in ("timestamps", "memory_ids", "parent_memory_ids", "next_memory_id"):
            tensor = getattr(state, name)
            if tensor.device != device:
                raise ValueError(f"state.{name} must be on the query device")
            if tensor.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"state.{name} must use an integer dtype")
        if count > self.capacity:
            raise ValueError("memory state exceeds configured capacity")

    def retrieve(
        self,
        query: torch.Tensor,
        state: CausalMemoryState,
        *,
        current_position: int,
    ) -> CausalMemoryRead:
        if query.ndim != 2 or query.shape[1] != self.d_model:
            raise ValueError("query must be [batch, d_model]")
        if isinstance(current_position, bool) or not isinstance(current_position, int) or current_position < 0:
            raise ValueError("current_position must be a non-negative integer")
        batch_size = query.shape[0]
        if query.device != self.summary_query.device or query.dtype != self.summary_query.dtype:
            raise ValueError("query must match memory module device and dtype")
        if not torch.isfinite(query).all().item():
            raise ValueError("query must be finite")
        self._validate_state(state, batch_size, query.device, query.dtype)
        count = state.keys.shape[1]
        if count == 0:
            empty_values = query.new_empty(batch_size, 0, self.d_model)
            empty_scores = query.new_empty(batch_size, 0)
            empty_ids = torch.empty(batch_size, 0, device=query.device, dtype=torch.long)
            empty_parents = torch.empty(
                batch_size, 0, self.retrieval_slots, device=query.device, dtype=torch.long,
            )
            return CausalMemoryRead(
                values=empty_values,
                mask=torch.empty(batch_size, 0, device=query.device, dtype=torch.bool),
                scores=empty_scores,
                memory_ids=empty_ids,
                parent_memory_ids=empty_parents,
            )

        # Strictly exclude entries at or after the current chunk's start.
        causal = state.timestamps < current_position
        if not causal.any().item():
            empty_values = query.new_empty(batch_size, 0, self.d_model)
            empty_scores = query.new_empty(batch_size, 0)
            empty_ids = torch.empty(batch_size, 0, device=query.device, dtype=torch.long)
            empty_parents = torch.empty(
                batch_size, 0, self.retrieval_slots, device=query.device, dtype=torch.long,
            )
            return CausalMemoryRead(
                values=empty_values,
                mask=torch.empty(batch_size, 0, device=query.device, dtype=torch.bool),
                scores=empty_scores,
                memory_ids=empty_ids,
                parent_memory_ids=empty_parents,
            )
        projected_query = self.query_projection(query)
        similarity = torch.einsum("bd,bnd->bn", projected_query, state.keys)
        similarity = similarity / (self.d_model ** 0.5)
        age = (current_position - state.timestamps).clamp_min(0).to(query.dtype)
        scores = (
            similarity
            + state.importance.clamp_min(self.importance_floor).log()
            - self.temporal_decay * age
        )
        scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
        # Different rows can have different numbers of causal entries. Keep a
        # fixed width and mask unavailable slots per request row.
        slots = min(self.retrieval_slots, count)
        top_scores, indices = torch.topk(scores, k=slots, dim=1)
        selected_causal = causal.gather(1, indices)
        weights = torch.softmax(top_scores.masked_fill(~selected_causal, torch.finfo(top_scores.dtype).min), dim=1)
        values = state.values.gather(
            1, indices.unsqueeze(-1).expand(-1, -1, self.d_model),
        )
        values = values * selected_causal.unsqueeze(-1).to(values.dtype)
        selected_ids = state.memory_ids.gather(1, indices)
        selected_parents = state.parent_memory_ids.gather(
            1, indices.unsqueeze(-1).expand(-1, -1, self.retrieval_slots),
        )
        return CausalMemoryRead(
            values=values * weights.unsqueeze(-1),
            mask=selected_causal,
            scores=top_scores,
            memory_ids=selected_ids,
            parent_memory_ids=selected_parents,
        )

    def write(
        self,
        hidden_states: torch.Tensor,
        state: CausalMemoryState,
        *,
        position_start: int,
        position_end: int,
        parent_memory_ids: torch.Tensor | None = None,
    ) -> CausalMemoryState:
        if hidden_states.ndim != 3 or hidden_states.shape[1] <= 0 or hidden_states.shape[2] != self.d_model:
            raise ValueError("hidden_states must be non-empty [batch, sequence, d_model]")
        if not torch.is_floating_point(hidden_states) or not torch.isfinite(hidden_states).all().item():
            raise ValueError("hidden_states must be finite floating-point values")
        if hidden_states.device != self.summary_query.device or hidden_states.dtype != self.summary_query.dtype:
            raise ValueError("hidden_states must match memory module device and dtype")
        if (
            isinstance(position_start, bool) or not isinstance(position_start, int)
            or isinstance(position_end, bool) or not isinstance(position_end, int)
            or position_start < 0 or position_end <= position_start
        ):
            raise ValueError("position range must be a valid non-empty half-open interval")
        batch_size = hidden_states.shape[0]
        self._validate_state(state, batch_size, hidden_states.device, hidden_states.dtype)
        if state.timestamps.numel() and not torch.all(state.timestamps < position_start).item():
            raise ValueError("cannot write a chunk before or overlapping an existing memory timestamp")
        queries = self.summary_query.expand(batch_size, -1, -1)
        summary, _ = self.summary_attention(
            queries, hidden_states, hidden_states, need_weights=False,
        )
        summary = self.summary_norm(queries + summary).squeeze(1)
        key = F.normalize(self.key_projection(summary), dim=-1)
        value = self.value_projection(summary)
        learned_importance = torch.sigmoid(self.importance_projection(summary)).squeeze(-1)
        if state.keys.shape[1]:
            novelty = 1.0 - torch.einsum("bd,bnd->bn", key, state.keys).amax(dim=1).clamp(-1, 1)
        else:
            novelty = torch.ones_like(learned_importance)
        importance = (
            learned_importance * 0.5 + novelty.to(learned_importance.dtype) * 0.5
        ).clamp(self.importance_floor, 1.0)

        if parent_memory_ids is None:
            parents = torch.full(
                (batch_size, self.retrieval_slots), -1,
                device=hidden_states.device, dtype=torch.long,
            )
        else:
            if parent_memory_ids.ndim != 2 or parent_memory_ids.shape[0] != batch_size:
                raise ValueError("parent_memory_ids must be [batch, parent_count]")
            if parent_memory_ids.device != hidden_states.device:
                raise ValueError("parent_memory_ids must be on the hidden-state device")
            if parent_memory_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("parent_memory_ids must use an integer dtype")
            parents = torch.full(
                (batch_size, self.retrieval_slots), -1,
                device=hidden_states.device, dtype=torch.long,
            )
            parent_count = min(self.retrieval_slots, parent_memory_ids.shape[1])
            if parent_count:
                candidate_parents = parent_memory_ids[:, :parent_count]
                is_reference = candidate_parents >= 0
                exists = (
                    candidate_parents.unsqueeze(-1) == state.memory_ids.unsqueeze(1)
                ).any(dim=-1)
                if not torch.all(~is_reference | exists).item():
                    raise ValueError("parent_memory_ids must reference existing prior memory entries")
                parents[:, :parent_count] = candidate_parents

        new_ids = state.next_memory_id.unsqueeze(1)
        new_timestamps = torch.full(
            (batch_size, 1), position_end - 1,
            device=hidden_states.device, dtype=torch.long,
        )
        keys = torch.cat((state.keys, key.unsqueeze(1)), dim=1)
        values = torch.cat((state.values, value.unsqueeze(1)), dim=1)
        importances = torch.cat((state.importance, importance.unsqueeze(1)), dim=1)
        timestamps = torch.cat((state.timestamps, new_timestamps), dim=1)
        memory_ids = torch.cat((state.memory_ids, new_ids), dim=1)
        parent_ids = torch.cat((state.parent_memory_ids, parents.unsqueeze(1)), dim=1)

        if keys.shape[1] > self.capacity:
            ages = (position_end - timestamps).clamp_min(0).to(importances.dtype)
            retention = importances * torch.exp(-self.temporal_decay * ages)
            keep = torch.topk(retention, k=self.capacity, dim=1).indices
            keep = keep.sort(dim=1).values
            keys = keys.gather(1, keep.unsqueeze(-1).expand(-1, -1, self.d_model))
            values = values.gather(1, keep.unsqueeze(-1).expand(-1, -1, self.d_model))
            importances = importances.gather(1, keep)
            timestamps = timestamps.gather(1, keep)
            memory_ids = memory_ids.gather(1, keep)
            parent_ids = parent_ids.gather(
                1, keep.unsqueeze(-1).expand(-1, -1, self.retrieval_slots),
            )

        return CausalMemoryState(
            keys=keys,
            values=values,
            importance=importances,
            timestamps=timestamps,
            memory_ids=memory_ids,
            parent_memory_ids=parent_ids,
            next_memory_id=state.next_memory_id + 1,
        )
