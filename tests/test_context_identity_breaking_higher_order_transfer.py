import torch

from scripts.context_identity_breaking_higher_order_transfer import (
    ALL_TUPLES,
    HELDOUT_TUPLES,
    TRAIN_TUPLES,
    HigherOrderFactorAddressModel,
    _namespace_ids,
    _target_positions,
    _namespace_ids_excluded_from_model_inputs,
    evaluate,
    train_one,
)


def test_three_factor_query_and_record_namespaces_are_disjoint():
    query_ids, record_ids = _namespace_ids(ALL_TUPLES)
    assert set(query_ids).isdisjoint(record_ids)
    assert len(query_ids) == len(ALL_TUPLES)
    assert len(record_ids) == len(ALL_TUPLES)


def test_three_factor_holdout_seals_compositions_but_not_individual_values():
    assert set(TRAIN_TUPLES).isdisjoint(HELDOUT_TUPLES)
    assert len(TRAIN_TUPLES) == 60
    assert len(HELDOUT_TUPLES) == 4
    for position in range(3):
        for factor in range(4):
            assert any(value[position] == factor for value in TRAIN_TUPLES)
    assert all(len(set(value)) > 1 for value in HELDOUT_TUPLES)


def test_three_factor_model_uses_factor_tuples_and_independent_encoders():
    model = HigherOrderFactorAddressModel(dimension=12)
    tuples = torch.tensor([[0, 1, 2], [3, 2, 1]], dtype=torch.long)
    scores = model(tuples, tuples)
    assert scores.shape == (2, 2)
    assert torch.isfinite(scores).all()


def test_three_factor_training_evaluator_reports_permutation_control():
    model, training = train_one(seed=1729, steps=5)
    result = evaluate(model)
    assert training["steps"] == 5
    assert 0.0 <= result["heldout_accuracy"] <= 1.0
    assert 0.0 <= result["attribute_permutation_equivariance_accuracy"] <= 1.0
    assert 0.0 <= result["factor_order_swap_accuracy"] <= 1.0
    assert 0.0 <= result["factor_order_swap_original_target_accuracy"] <= 1.0
    assert len(result["heldout_predictions"]) == 4
    assert len(result["heldout_targets"]) == 4


def test_three_factor_permutation_targets_are_remapped_and_namespace_ids_are_excluded():
    permuted = [((a + 1) % 4, b, c) for a, b, c in ALL_TUPLES]
    targets = _target_positions(HELDOUT_TUPLES, permuted)
    index = {value: i for i, value in enumerate(permuted)}
    assert targets.tolist() == [index[value] for value in HELDOUT_TUPLES]
    query_ids, record_ids = _namespace_ids(ALL_TUPLES)
    assert _namespace_ids_excluded_from_model_inputs(query_ids, record_ids, torch.tensor(TRAIN_TUPLES))

