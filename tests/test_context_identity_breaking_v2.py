import torch

from scripts.context_identity_breaking_v2 import (
    ALL_KEYS,
    ALL_PAIRS,
    HELDOUT_KEYS,
    HELDOUT_PAIRS,
    RELATION_COUNT,
    RHS_VALUE_IDS,
    SEMANTIC_ENTITY_IDS,
    TRAIN_KEYS,
    TRAIN_PAIRS,
    FactorAddressReader,
    _evaluate,
    _prompt_ids,
    _schedule_audit,
    _train_one,
    build_model_for_seed,
    build_seed_data,
)


def test_factor_split_is_disjoint_and_every_factor_value_is_seen():
    assert set(TRAIN_PAIRS).isdisjoint(HELDOUT_PAIRS)
    assert set(TRAIN_PAIRS) | set(HELDOUT_PAIRS) == set(ALL_PAIRS)
    assert len(TRAIN_PAIRS) == 24
    assert len(HELDOUT_PAIRS) == 12
    assert all(any(a == value for a, _ in TRAIN_PAIRS) for value in range(6))
    assert all(any(b == value for _, b in TRAIN_PAIRS) for value in range(6))
    assert set(TRAIN_KEYS).isdisjoint(HELDOUT_KEYS)
    assert set(TRAIN_KEYS) | set(HELDOUT_KEYS) == set(ALL_KEYS)


def test_query_and_record_prompts_use_disjoint_randomized_namespaces():
    data = build_seed_data(1729)
    query = _prompt_ids(ALL_KEYS, "query", data["query_maps"])
    record = _prompt_ids(ALL_KEYS, "record", data["record_maps"])
    query_tokens = set(query.reshape(-1).tolist()) - {1, 2, 3}
    record_tokens = set(record.reshape(-1).tolist()) - {1, 4, 3}
    assert query_tokens.isdisjoint(record_tokens)
    assert set(SEMANTIC_ENTITY_IDS).isdisjoint(set(query.reshape(-1).tolist()))
    assert set(SEMANTIC_ENTITY_IDS).isdisjoint(set(record.reshape(-1).tolist()))
    assert data["query_factor_mapping_sha256"] != data["record_factor_mapping_sha256"]
    assert _schedule_audit(data)["query_record_token_namespaces_disjoint"]


def test_factor_and_rhs_mappings_are_randomized_per_seed():
    first = build_seed_data(1729)
    second = build_seed_data(2718)
    assert first["rhs_mapping_sha256"] != second["rhs_mapping_sha256"]
    assert first["query_factor_mapping_sha256"] != second["query_factor_mapping_sha256"]
    assert first["record_factor_mapping_sha256"] != second["record_factor_mapping_sha256"]


def test_same_lhs_has_distinct_relation_rhs_distractors():
    data = build_seed_data(2718)
    for a, b in ALL_PAIRS:
        values = {data["rhs_map"][(a, b, relation)] for relation in range(RELATION_COUNT)}
        assert len(values) == RELATION_COUNT
    assert len(set(RHS_VALUE_IDS)) == len(ALL_KEYS)


def test_seed_schedule_audit_rejects_heldout_key_leakage():
    data = build_seed_data(3141)
    assert all(_schedule_audit(data).values())
    leaked = dict(data)
    leaked["train_keys"] = tuple(data["train_keys"]) + (data["heldout_keys"][0],)
    audit = _schedule_audit(leaked)
    assert not audit["training_keys_disjoint_from_heldout"]
    assert not audit["training_keys_exactly_match_declared_train_split"]


def test_global_margin_and_acceptance_fail_for_degenerate_model():
    data = build_seed_data(5772)
    model = build_model_for_seed(5772)
    reader = FactorAddressReader(model.config.d_model, "fixed_identity", 5772)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for parameter in reader.parameters():
            parameter.zero_()
    result = _evaluate(
        model, reader, data, data["heldout_keys"], data["all_keys"]
    )
    assert result["accuracy"] < 0.95
    assert result["positive_margin_rate"] == 0.0
    assert result["minimum_margin"] == 0.0
    assert all(row["margin"] <= 0.0 for row in result["rows"])


def test_one_step_training_emits_a_reproducible_schedule_fingerprint():
    (_, _, data), training = _train_one(1729, "shared_learnable", 1)
    assert training["steps"] == 1
    assert len(training["schedule_sha256"]) == 64
    assert training["schedule_sha256"]
    assert training["label_map_is_identity"]
    assert len(training["label_map_sha256"]) == 64
    assert _schedule_audit(data)["training_keys_disjoint_from_heldout"]

    (_, _, _), shuffled = _train_one(
        1729, "shared_learnable", 1, shuffle_labels=True
    )
    assert not shuffled["label_map_is_identity"]
    assert shuffled["shuffle_labels"] is True


def test_zero_step_training_is_rejected():
    import pytest
    from scripts.context_identity_breaking_v2 import run

    with pytest.raises(ValueError, match="steps must be a positive integer"):
        run(0)
