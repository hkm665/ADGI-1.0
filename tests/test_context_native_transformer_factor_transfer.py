import torch

from scripts.context_native_transformer_factor_transfer import (
    ALL_PAIRS,
    HELDOUT_PAIRS,
    TRAIN_PAIRS,
    QUERY_ROLE_ID,
    RECORD_ROLE_ID,
    _namespace_ids,
    _target_positions,
    _namespace_ids_excluded_from_model_inputs,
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
    for position in range(2):
        for factor in range(4):
            assert any(pair[position] == factor for pair in TRAIN_PAIRS)
    assert all(a != b for a, b in HELDOUT_PAIRS)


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
    assert training["steps"] == 2
    assert 0.0 <= result["heldout_accuracy"] <= 1.0
    assert 0.0 <= result["attribute_permutation_equivariance_accuracy"] <= 1.0
    assert 0.0 <= result["factor_order_swap_accuracy"] <= 1.0
    assert 0.0 <= result["factor_order_swap_original_target_accuracy"] <= 1.0
    assert len(result["heldout_predictions"]) == len(HELDOUT_PAIRS)


def test_native_transformer_namespace_ids_are_excluded_from_actual_prompt_inputs():
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    actual_inputs = torch.cat((
        _prompt_ids(TRAIN_PAIRS, QUERY_ROLE_ID).reshape(-1),
        _prompt_ids(TRAIN_PAIRS, RECORD_ROLE_ID).reshape(-1),
    ))
    assert _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, actual_inputs)


def test_native_permuted_record_targets_are_remapped():
    permuted = [(a, (b + 1) % 4) for a, b in ALL_PAIRS]
    targets = _target_positions(HELDOUT_PAIRS, permuted)
    index = {pair: i for i, pair in enumerate(permuted)}
    assert targets.tolist() == [index[pair] for pair in HELDOUT_PAIRS]

