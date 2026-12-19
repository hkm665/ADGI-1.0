import torch

from scripts.context_factorized_disjoint_namespace_native_kv import (
    TRAIN_IDS,
    HELDOUT_IDS,
    TRAIN_PAIRS,
    HELDOUT_PAIRS,
    SYMBOL_TO_PAIR,
    QUERY_A_BASE,
    QUERY_B_BASE,
    RECORD_A_BASE,
    RECORD_B_BASE,
    _prompt_ids,
    build_factorized_model,
    train_one,
    _evaluate,
)
from scripts.context_shared_metric_unseen_symbol import make_program


def test_factorized_symbol_split_is_disjoint_and_covers_each_factor_value():
    assert set(TRAIN_IDS).isdisjoint(HELDOUT_IDS)
    assert set(TRAIN_PAIRS).isdisjoint(HELDOUT_PAIRS)
    assert len(SYMBOL_TO_PAIR) == len(TRAIN_IDS) + len(HELDOUT_IDS)
    assert len(set(SYMBOL_TO_PAIR.values())) == len(SYMBOL_TO_PAIR)
    for value in range(6):
        assert any(a == value for a, _ in TRAIN_PAIRS)
    for value in range(8):
        assert any(b == value for _, b in TRAIN_PAIRS)


def test_query_and_record_prompts_use_disjoint_attribute_token_namespaces():
    query = _prompt_ids([TRAIN_IDS[0], HELDOUT_IDS[0]], "query")
    record = _prompt_ids([TRAIN_IDS[0], HELDOUT_IDS[0]], "record")
    assert query.shape == record.shape == (2, 5)
    query_attribute_tokens = set(query[:, 2:4].reshape(-1).tolist())
    record_attribute_tokens = set(record[:, 2:4].reshape(-1).tolist())
    assert query_attribute_tokens.isdisjoint(record_attribute_tokens)
    assert query[:, 1].tolist() == [2, 2]
    assert record[:, 1].tolist() == [4, 4]
    assert query[:, 0].tolist() == record[:, 0].tolist() == [1, 1]
    assert query[:, 4].tolist() == record[:, 4].tolist() == [3, 3]
    assert int(query.max()) < 128 and int(record.max()) < 128


def test_factorized_prompts_never_contain_semantic_variable_ids():
    prompts = torch.cat((
        _prompt_ids(TRAIN_IDS + HELDOUT_IDS, "query"),
        _prompt_ids(TRAIN_IDS + HELDOUT_IDS, "record"),
    ))
    semantic_ids = set(TRAIN_IDS + HELDOUT_IDS)
    assert semantic_ids.isdisjoint(set(prompts.reshape(-1).tolist()))


def test_native_factorized_model_runs_one_training_step_and_evaluates():
    schedule_program = make_program(__import__("random").Random(1729), 2, TRAIN_IDS)
    model = build_factorized_model(1729)
    assert model.config.vocab_size == 128
    (trained_model, trained_reader), training = train_one(
        1729, [[schedule_program]], "fixed_identity"
    )
    rows = _evaluate(trained_model, trained_reader, [schedule_program])
    assert training["steps"] == 1
    assert len(rows) == 1
    assert 0.0 <= float(rows[0]["correct"]) <= 1.0
    assert rows[0]["hops_reached"] >= 1


def test_record_factor_shift_is_an_explicit_corruption_control():
    model = build_factorized_model(2718)
    record = _prompt_ids([TRAIN_IDS[0]], "record")
    shifted_record = _prompt_ids([TRAIN_IDS[0]], "record", shift_record_b=1)
    assert not torch.equal(record[:, 2:4], shifted_record[:, 2:4])
