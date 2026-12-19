import torch

from scripts.context_native_transformer_factor_transfer import (
    ALL_PAIRS,
    HELDOUT_PAIRS,
    TRAIN_PAIRS,
    QUERY_ROLE_ID,
    RECORD_ROLE_ID,
    _namespace_ids,
    _prompt_ids,
    _encode,
    build_model_for_seed,
    evaluate,
    train_one,
)


def test_native_transformer_factor_prompts_use_attributes_not_symbol_ids():
    prompts = _prompt_ids([(0, 1), (2, 3)], QUERY_ROLE_ID)
    assert prompts.tolist() == [[1, 2, 10, 21, 3], [1, 2, 12, 23, 3]]
    assert max(max(row) for row in prompts.tolist()) < 64


def test_native_transformer_query_and_record_symbol_namespaces_are_disjoint():
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    assert set(query_ids).isdisjoint(record_ids)
    assert len(query_ids) == len(ALL_PAIRS)
    assert len(record_ids) == len(ALL_PAIRS)


def test_native_transformer_factor_holdout_keeps_each_factor_value_seen():
    assert set(TRAIN_PAIRS).isdisjoint(HELDOUT_PAIRS)
    assert len(HELDOUT_PAIRS) == 12
    assert any(a != b for a, b in HELDOUT_PAIRS)
    for factor in range(6):
        assert any(a == factor for a, _ in TRAIN_PAIRS)
        assert any(b == factor for _, b in TRAIN_PAIRS)


def test_native_factor_order_is_encoded_positionally():
    forward = _prompt_ids([(1, 2)], QUERY_ROLE_ID)
    reversed_order = _prompt_ids([(2, 1)], QUERY_ROLE_ID)
    assert not torch.equal(forward, reversed_order)


def test_native_prompt_guard_rejects_opaque_symbol_namespace_ids():
    import pytest
    with pytest.raises(ValueError, match="symbol IDs are not accepted"):
        _prompt_ids([(50_000, 0)], QUERY_ROLE_ID)
    with pytest.raises(ValueError, match="symbol IDs are not accepted"):
        _prompt_ids([(60_000, 0)], RECORD_ROLE_ID)


def test_native_transformer_encodes_query_and_record_roles():
    model = build_model_for_seed(1729)
    query = _encode(model, [(0, 1), (2, 3)], QUERY_ROLE_ID)
    record = _encode(model, [(0, 1), (2, 3)], RECORD_ROLE_ID)
    assert query.shape == record.shape == (2, model.config.d_model)
    assert torch.isfinite(query).all()
    assert torch.isfinite(record).all()
    assert not torch.equal(query, record)


def test_native_transformer_training_and_evaluation_contract():
    (model, reader), training = train_one(seed=1729, steps=2)
    result = evaluate(model, reader)
    expected_ordered_pairs = sum(
        1 for a, b in HELDOUT_PAIRS if a < b and (b, a) in set(HELDOUT_PAIRS)
    )
    assert training["steps"] == 2
    assert training["parameters_updated"] is True
    assert training["parameter_delta_norm"] > 0.0
    assert torch.isfinite(torch.tensor(training["loss_first_20"]))
    assert torch.isfinite(torch.tensor(training["loss_last_20"]))
    assert result["ordered_pair_swap_count"] == expected_ordered_pairs == 5
    assert len(result["heldout_predictions"]) == len(HELDOUT_PAIRS)
    assert len(result["relabeling_targets"]) == len(HELDOUT_PAIRS)


def test_zeroed_native_model_and_reader_fail_heldout_retrieval():
    (model, reader), _ = train_one(seed=1729, steps=1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for parameter in reader.parameters():
            parameter.zero_()
    result = evaluate(model, reader)
    assert result["heldout_accuracy"] < 0.50
    assert result["ordered_pair_swap_count"] == 5
