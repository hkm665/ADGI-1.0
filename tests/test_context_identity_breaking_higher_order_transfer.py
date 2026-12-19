import torch

from scripts.context_identity_breaking_higher_order_transfer import (
    ALL_TUPLES,
    HELDOUT_TUPLES,
    TRAIN_TUPLES,
    HigherOrderFactorAddressModel,
    _namespace_ids,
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
    assert len(TRAIN_TUPLES) == 144
    assert len(HELDOUT_TUPLES) == 72
    assert any(len(set(value)) > 1 for value in HELDOUT_TUPLES)
    for position in range(3):
        for factor in range(6):
            assert any(value[position] == factor for value in TRAIN_TUPLES)


def test_three_factor_encoder_rejects_namespace_ids_at_runtime():
    model = HigherOrderFactorAddressModel(dimension=12)
    with torch.no_grad():
        try:
            model.encode_query(torch.tensor([[30_000, 0, 0]], dtype=torch.long))
        except ValueError as exc:
            assert "symbol IDs are not accepted" in str(exc)
        else:
            raise AssertionError("query encoder accepted an opaque namespace ID")
        try:
            model.encode_records(torch.tensor([[40_000, 0, 0]], dtype=torch.long))
        except ValueError as exc:
            assert "symbol IDs are not accepted" in str(exc)
        else:
            raise AssertionError("record encoder accepted an opaque namespace ID")


def test_three_factor_model_uses_factor_tuples_and_independent_encoders():
    model = HigherOrderFactorAddressModel(dimension=12)
    tuples = torch.tensor([[0, 1, 2], [3, 2, 1]], dtype=torch.long)
    scores = model(tuples, tuples)
    assert scores.shape == (2, 2)
    assert torch.isfinite(scores).all()


def test_three_factor_training_evaluator_reports_relabeling_invariance():
    model, training = train_one(seed=1729, steps=5)
    result = evaluate(model)
    assert training["steps"] == 5
    assert 0.0 <= result["heldout_accuracy"] <= 1.0
    assert 0.0 <= result["record_relabeling_invariance_accuracy"] <= 1.0
    assert len(result["heldout_predictions"]) == 72
    assert len(result["heldout_targets"]) == 72
    assert len(result["relabeling_targets"]) == 72
