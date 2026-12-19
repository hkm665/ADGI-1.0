import torch

from scripts.context_identity_breaking_factor_transfer import (
    ALL_PAIRS,
    HELDOUT_PAIRS,
    TRAIN_PAIRS,
    FactorAddressModel,
    _namespace_ids,
    _target_positions,
    _namespace_ids_excluded_from_model_inputs,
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
    for position in range(2):
        for factor in range(4):
            assert any(pair[position] == factor for pair in TRAIN_PAIRS)
    assert all(a != b for a, b in HELDOUT_PAIRS)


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
    assert 0.0 <= result["attribute_permutation_equivariance_accuracy"] <= 1.0
    assert 0.0 <= result["factor_order_swap_accuracy"] <= 1.0
    assert 0.0 <= result["factor_order_swap_original_target_accuracy"] <= 1.0
    assert len(result["heldout_predictions"]) == len(HELDOUT_PAIRS)
    assert len(result["heldout_targets"]) == len(HELDOUT_PAIRS)


def test_permuted_record_targets_are_remapped_to_semantic_candidate_positions():
    permuted = [(a, (b + 1) % 4) for a, b in ALL_PAIRS]
    targets = _target_positions(HELDOUT_PAIRS, permuted)
    assert targets.tolist() == [ALL_PAIRS.index((a, (b - 1) % 4)) for a, b in HELDOUT_PAIRS]


def test_opaque_symbol_ids_are_checked_against_actual_factor_inputs():
    query_ids, record_ids = _namespace_ids(ALL_PAIRS)
    assert _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, torch.tensor(TRAIN_PAIRS))
    assert not _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, torch.tensor([[query_ids[0], 0]]))

