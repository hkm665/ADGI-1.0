import torch

from scripts.context_identity_breaking_factor_transfer import (
    ALL_PAIRS,
    HELDOUT_PAIRS,
    TRAIN_PAIRS,
    LOW_SAMPLE_PAIRS,
    SAMPLE_SIZES,
    FactorAddressModel,
    _namespace_ids,
    _sample_pairs,
    _runtime_namespace_guard_passes,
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


def test_factor_encoder_consumes_attributes_and_rejects_namespace_ids():
    model = FactorAddressModel(dimension=8)
    pairs = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    scores = model(pairs, pairs)
    assert scores.shape == (2, 2)
    assert torch.isfinite(scores).all()
    with torch.no_grad():
        try:
            model.encode_query(torch.tensor([[10_000, 0]], dtype=torch.long))
        except ValueError as exc:
            assert "symbol IDs are not accepted" in str(exc)
        else:
            raise AssertionError("query encoder accepted an opaque namespace ID")
        try:
            model.encode_records(torch.tensor([[20_000, 0]], dtype=torch.long))
        except ValueError as exc:
            assert "symbol IDs are not accepted" in str(exc)
        else:
            raise AssertionError("record encoder accepted an opaque namespace ID")
    assert _runtime_namespace_guard_passes(model, [10_000], [20_000])


def test_low_sample_anchor_covers_each_factor_value_exactly_once_per_position():
    assert set(LOW_SAMPLE_PAIRS).issubset(TRAIN_PAIRS)
    assert len(LOW_SAMPLE_PAIRS) == 6
    assert sorted(a for a, _ in LOW_SAMPLE_PAIRS) == list(range(6))
    assert sorted(b for _, b in LOW_SAMPLE_PAIRS) == list(range(6))


def test_sample_efficiency_subsets_are_nested_and_have_exact_sizes():
    assert SAMPLE_SIZES == (6, 8, 12, 16, 24)
    samples = [_sample_pairs(size) for size in SAMPLE_SIZES]
    assert all(len(sample) == size for sample, size in zip(samples, SAMPLE_SIZES))
    assert all(set(left).issubset(right) for left, right in zip(samples, samples[1:]))


def test_training_and_heldout_evaluator_emit_relabeling_invariance_control():
    model, training = train_one(seed=1729, steps=5)
    result = evaluate(model)
    expected_ordered_pairs = sum(
        1 for a, b in HELDOUT_PAIRS if a < b and (b, a) in set(HELDOUT_PAIRS)
    )
    assert training["steps"] == 5
    assert torch.isfinite(torch.tensor(training["loss_first_20"]))
    assert torch.isfinite(torch.tensor(training["loss_last_20"]))
    assert result["ordered_pair_swap_count"] == expected_ordered_pairs == 5
    assert len(result["heldout_predictions"]) == len(HELDOUT_PAIRS)
    assert len(result["heldout_targets"]) == len(HELDOUT_PAIRS)
    assert result["heldout_targets"] == [ALL_PAIRS.index(pair) for pair in HELDOUT_PAIRS]
    assert len(result["relabeling_targets"]) == len(HELDOUT_PAIRS)


def test_zeroed_factor_model_fails_heldout_retrieval():
    model = FactorAddressModel()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    result = evaluate(model)
    assert result["heldout_accuracy"] < 0.50
    assert result["ordered_pair_swap_count"] == 5


def test_label_shuffle_control_is_explicitly_a_permuted_training_target():
    model, training = train_one(seed=1729, steps=2, shuffle_labels=True)
    assert training["labels_shuffled"] is True
    assert sorted(training["label_permutation"]) == list(range(len(TRAIN_PAIRS)))
    assert training["label_permutation"] != list(range(len(TRAIN_PAIRS)))
