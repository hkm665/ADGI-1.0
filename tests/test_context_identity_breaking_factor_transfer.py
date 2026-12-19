import torch

from scripts.context_identity_breaking_factor_transfer import (
    ALL_PAIRS,
    HELDOUT_PAIRS,
    TRAIN_PAIRS,
    FactorAddressModel,
    _namespace_ids,
    _validate_factor_tensor,
    _coverage_preserving_pairs,
    _derangement,
    evaluate,
    train_one,
)


def test_query_and_record_symbol_namespaces_are_disjoint_and_opaque():
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    assert set(query_ids).isdisjoint(record_ids)
    assert len(set(query_ids)) == len(ALL_PAIRS)
    assert len(set(record_ids)) == len(ALL_PAIRS)


def test_heldout_factor_compositions_are_absent_but_each_factor_is_seen():
    assert set(TRAIN_PAIRS).isdisjoint(HELDOUT_PAIRS)
    assert len(TRAIN_PAIRS) + len(HELDOUT_PAIRS) == len(ALL_PAIRS)
    assert len(HELDOUT_PAIRS) == 12
    assert any(a != b for a, b in HELDOUT_PAIRS)
    for factor in range(6):
        assert any(a == factor for a, _ in TRAIN_PAIRS)
        assert any(b == factor for _, b in TRAIN_PAIRS)


def test_factor_encoder_consumes_attributes_not_symbol_ids():
    model = FactorAddressModel(dimension=8)
    pairs = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    scores = model(pairs, pairs)
    assert scores.shape == (2, 2)
    assert torch.isfinite(scores).all()


def test_training_and_heldout_evaluator_emit_separate_positive_and_negative_controls():
    model, training = train_one(seed=1729, steps=5)
    result = evaluate(model)
    assert training["steps"] == 5
    assert 0.0 <= result["heldout_accuracy"] <= 1.0
    assert 0.0 <= result["record_attribute_corruption_original_identity_accuracy"] <= 1.0
    assert 0.0 <= result["record_relabeling_equivariance_accuracy"] <= 1.0
    assert len(result["heldout_predictions"]) == len(HELDOUT_PAIRS)
    assert len(result["heldout_targets"]) == len(HELDOUT_PAIRS)
    assert len(result["relabel_equivariance_targets"]) == len(HELDOUT_PAIRS)

def test_actual_model_input_guard_rejects_namespace_ids():
    import pytest
    valid = torch.tensor([[0, 1], [5, 4]], dtype=torch.long)
    assert _validate_factor_tensor(valid)
    invalid = torch.tensor([[0, 1], [10_000, 4]], dtype=torch.long)
    with pytest.raises(ValueError, match="namespace IDs"):
        _validate_factor_tensor(invalid)


def test_sample_size_subsets_preserve_each_factor_value_at_each_position():
    for seed in (1729, 2718, 31415):
        for size in (6, 8, 12, 18, 24):
            subset = _coverage_preserving_pairs(seed, size)
            assert len(subset) == size
            for factor in range(6):
                assert any(a == factor for a, _ in subset)
                assert any(b == factor for _, b in subset)


def test_random_label_mapping_is_a_derangement():
    import random
    mapping = _derangement(12, random.Random(1729))
    assert len(mapping) == 12
    assert sorted(mapping) == list(range(12))
    assert all(index != value for index, value in enumerate(mapping))


def test_order_swapped_evaluation_is_reported():
    model, _ = train_one(seed=1729, steps=2)
    result = evaluate(model)
    assert 0.0 <= result["order_swapped_accuracy"] <= 1.0
