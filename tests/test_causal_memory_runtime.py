from dataclasses import replace

import pytest
import torch

from adgi.causal_memory_runtime import CausalMemoryRuntime


def _runtime(*, capacity=4, retrieval_slots=2):
    return CausalMemoryRuntime(
        d_model=8,
        n_heads=2,
        capacity=capacity,
        retrieval_slots=retrieval_slots,
        temporal_decay=1e-4,
    )


def test_memory_is_unavailable_until_the_next_chunk_and_has_explicit_parent_chain():
    torch.manual_seed(101)
    runtime = _runtime()
    state = runtime.empty_state(1, device="cpu", dtype=torch.float32)
    first_hidden = torch.randn(1, 3, 8)
    state = runtime.write(first_hidden, state, position_start=0, position_end=3)

    same_chunk_read = runtime.retrieve(
        torch.randn(1, 8), state, current_position=2,
    )
    assert same_chunk_read.values.shape[1] == 0

    next_chunk_read = runtime.retrieve(
        torch.randn(1, 8), state, current_position=3,
    )
    assert next_chunk_read.memory_ids.tolist() == [[0]]
    assert next_chunk_read.mask.tolist() == [[True]]

    second_hidden = torch.randn(1, 3, 8)
    state = runtime.write(
        second_hidden,
        state,
        position_start=3,
        position_end=6,
        parent_memory_ids=next_chunk_read.memory_ids,
    )
    assert state.memory_ids.tolist() == [[0, 1]]
    assert state.parent_memory_ids[0, 1, 0].item() == 0
    assert state.timestamps.tolist() == [[2, 5]]


def test_retrieval_handles_batch_rows_with_different_causal_availability():
    runtime = _runtime()
    state = runtime.empty_state(2, device="cpu", dtype=torch.float32)
    state = runtime.write(
        torch.randn(2, 3, 8),
        state,
        position_start=0,
        position_end=3,
    )
    timestamps = state.timestamps.clone()
    timestamps[1, 0] = 5
    state = replace(state, timestamps=timestamps)

    result = runtime.retrieve(
        torch.randn(2, 8), state, current_position=5,
    )
    assert result.values.shape == (2, 1, 8)
    assert result.mask.tolist() == [[True], [False]]
    assert torch.count_nonzero(result.values[1]).item() == 0


def test_memory_capacity_is_bounded_and_ids_remain_monotonic():
    torch.manual_seed(103)
    runtime = _runtime(capacity=2, retrieval_slots=2)
    state = runtime.empty_state(1, device="cpu", dtype=torch.float32)
    for index in range(3):
        start = index * 3
        read = runtime.retrieve(
            torch.randn(1, 8), state, current_position=start,
        )
        state = runtime.write(
            torch.randn(1, 3, 8),
            state,
            position_start=start,
            position_end=start + 3,
            parent_memory_ids=read.memory_ids if read.memory_ids.shape[1] else None,
        )
    assert state.keys.shape == (1, 2, 8)
    assert state.memory_ids.shape[1] == 2
    assert state.next_memory_id.tolist() == [3]
    assert len(set(state.memory_ids[0].tolist())) == 2


def test_eviction_uses_importance_and_temporal_decay_and_preserves_survivor_ids():
    torch.manual_seed(109)
    runtime = _runtime(capacity=2, retrieval_slots=2)
    runtime.temporal_decay = 0.1
    with torch.no_grad():
        runtime.key_projection.weight.zero_()
        runtime.importance_projection.weight.zero_()
        runtime.importance_projection.bias.zero_()
    state = runtime.empty_state(1, device="cpu", dtype=torch.float32)
    for index in range(2):
        start = index * 3
        state = runtime.write(
            torch.randn(1, 3, 8), state,
            position_start=start, position_end=start + 3,
        )
    # Make the retention ordering explicit and deterministic:
    # entry 0: 0.99 * exp(-0.7), entry 1: 0.20 * exp(-0.4).
    state = replace(
        state,
        importance=torch.tensor([[0.99, 0.20]]),
        timestamps=torch.tensor([[2, 5]]),
    )
    state = runtime.write(
        torch.randn(1, 3, 8), state,
        position_start=6, position_end=9,
    )
    # The new entry has importance 0.75 (zero key similarity => novelty 1).
    # Entry 0 outranks entry 1 after age decay, so entry 1 is evicted.
    assert state.memory_ids.tolist() == [[0, 2]]
    assert state.next_memory_id.tolist() == [3]
    assert state.timestamps.tolist() == [[2, 8]]


def test_memory_rejects_overlapping_or_future_parent_links():
    runtime = _runtime()
    state = runtime.empty_state(1, device="cpu", dtype=torch.float32)
    state = runtime.write(
        torch.randn(1, 3, 8), state, position_start=0, position_end=3,
    )
    with pytest.raises(ValueError, match="existing memory timestamp"):
        runtime.write(
            torch.randn(1, 2, 8), state, position_start=2, position_end=4,
        )
    with pytest.raises(ValueError, match="existing prior memory"):
        runtime.write(
            torch.randn(1, 2, 8),
            state,
            position_start=3,
            position_end=5,
            parent_memory_ids=torch.tensor([[999]]),
        )


def test_retrieved_memory_remains_differentiable():
    torch.manual_seed(107)
    runtime = _runtime()
    state = runtime.empty_state(1, device="cpu", dtype=torch.float32)
    hidden = torch.randn(1, 3, 8, requires_grad=True)
    state = runtime.write(hidden, state, position_start=0, position_end=3)
    query = torch.randn(1, 8, requires_grad=True)
    read = runtime.retrieve(query, state, current_position=3)
    loss = read.values.square().sum() + read.scores.sum()
    loss.backward()

    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert torch.count_nonzero(hidden.grad).item() > 0
    assert runtime.key_projection.weight.grad is not None
    assert runtime.value_projection.weight.grad is not None
    assert runtime.query_projection.weight.grad is not None
