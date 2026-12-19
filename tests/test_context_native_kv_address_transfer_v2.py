import torch
import pytest

from scripts.context_native_kv_address_transfer_v2 import (
    ALL_PAIRS,
    HELDOUT_PAIRS,
    TRAIN_PAIRS,
    RHS_TOKENS,
    QUERY_ROLE_ID,
    _assert_split_and_schedule,
    _build_schedule,
    _build_value_mapping,
    _copy_distribution,
    _prompt_ids,
    _training_target_map,
    _permuted_value_mapping,
    SharedAddressReader,
)


def test_train_and_heldout_compositions_are_disjoint_and_complete():
    assert len(ALL_PAIRS) == 36
    assert len(TRAIN_PAIRS) == 24
    assert len(HELDOUT_PAIRS) == 12
    assert set(TRAIN_PAIRS).isdisjoint(HELDOUT_PAIRS)
    assert set(TRAIN_PAIRS) | set(HELDOUT_PAIRS) == set(ALL_PAIRS)
    for factor in range(6):
        assert any(a == factor for a, _ in TRAIN_PAIRS)
        assert any(b == factor for _, b in TRAIN_PAIRS)


def test_random_rhs_mapping_is_bijective_and_heldout_values_are_unseen():
    mapping = _build_value_mapping(1729)
    assert set(mapping) == set(ALL_PAIRS)
    assert set(mapping.values()) == set(RHS_TOKENS)
    train_values = {mapping[pair] for pair in TRAIN_PAIRS}
    heldout_values = {mapping[pair] for pair in HELDOUT_PAIRS}
    assert train_values.isdisjoint(heldout_values)
    assert len(train_values) == 24
    assert len(heldout_values) == 12


def test_training_schedule_never_contains_heldout_keys_or_values():
    mapping = _build_value_mapping(2718)
    schedule, digest = _build_schedule(2718, 7)
    _assert_split_and_schedule(mapping, schedule)
    assert len(digest) == 64
    for row in schedule:
        assert set(row["queries"]) <= set(TRAIN_PAIRS)
        assert set(row["records"]) <= set(TRAIN_PAIRS)
        assert set(mapping[pair] for pair in row["records"]).isdisjoint(
            {mapping[pair] for pair in HELDOUT_PAIRS}
        )


def test_prompt_encoder_accepts_only_factor_indices_not_opaque_ids():
    prompt = _prompt_ids(((0, 1), (5, 4)), QUERY_ROLE_ID)
    assert prompt.shape == (2, 5)
    assert prompt.tolist()[0] == [1, 2, 10, 21, 3]
    with pytest.raises(ValueError, match="symbol IDs are forbidden"):
        _prompt_ids(((50_000, 1),), QUERY_ROLE_ID)


def test_query_and_record_share_the_same_address_projection():
    reader = SharedAddressReader(32)
    assert list(name for name, _ in reader.named_parameters()) == ["projection.weight"]
    query = torch.randn(3, 32)
    records = torch.randn(5, 32)
    scores = reader.score(query, records)
    assert scores.shape == (3, 5)
    assert torch.isfinite(scores).all()


def test_copy_distribution_copies_candidate_values_not_record_indices():
    scores = torch.tensor([[5.0, 0.0, -2.0], [0.0, 5.0, -2.0]])
    rhs_ids = torch.tensor([31, 47, 59])
    probabilities, weights = _copy_distribution(scores, rhs_ids)
    assert probabilities.argmax(dim=-1).tolist() == [31, 47]
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones(2))
    assert weights.argmax(dim=-1).tolist() == [0, 1]


def test_label_shuffle_changes_query_to_rhs_targets_without_new_values():
    mapping = _build_value_mapping(31415)
    shuffled = _training_target_map(mapping, 31415, shuffle_labels=True)
    original = {pair: mapping[pair] for pair in TRAIN_PAIRS}
    assert set(shuffled.values()) == set(original.values())
    assert shuffled != original


def test_record_value_negative_control_is_a_random_derangement():
    mapping = _build_value_mapping(42424)
    permuted = _permuted_value_mapping(mapping, 42424)
    assert set(permuted) == set(mapping)
    assert set(permuted.values()) == set(mapping.values())
    assert all(permuted[pair] != mapping[pair] for pair in ALL_PAIRS)
