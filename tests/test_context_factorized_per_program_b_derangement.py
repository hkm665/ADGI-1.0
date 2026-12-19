import random

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base
from scripts.context_factorized_per_program_b_derangement import (
    _factor_ambiguity,
    _paired_sign_test,
    _per_hop_diagnostics,
    _prompt_ids,
    make_per_a_b_derangement,
)


def test_each_a_group_gets_a_seeded_random_b_derangement():
    first = make_per_a_b_derangement(1729)
    second = make_per_a_b_derangement(1729)
    assert first == second
    assert set(first) == set(range(base.FACTOR_A_VALUES))
    permutations = set()
    for a_value, mapping in first.items():
        expected = set(range(base.FACTOR_B_VALUES))
        assert set(mapping) == expected
        assert set(mapping.values()) == expected
        assert all(source != target for source, target in mapping.items())
        permutations.add(tuple(mapping[b] for b in range(base.FACTOR_B_VALUES)))
    # A groups are drawn independently; they must not all share one global B shift.
    assert len(permutations) > 1


def test_per_program_b_derangement_changes_record_b_only_and_preserves_query():
    program = base.make_program(random.Random(31415), 4, base.TRAIN_IDS)
    mapping = make_per_a_b_derangement(991)
    original_query = _prompt_ids([program["query_variable"]], "query")
    transformed_query = _prompt_ids(
        [program["query_variable"]], "query",
        condition="b_deranged", b_derangement=mapping,
    )
    assert torch.equal(original_query, transformed_query)

    lhs_ids = [row[0] for row in program["records"]]
    original_records = _prompt_ids(lhs_ids, "record")
    transformed_records = _prompt_ids(
        lhs_ids, "record", condition="b_deranged", b_derangement=mapping,
    )
    assert torch.equal(original_records[:, 2], transformed_records[:, 2])
    assert torch.all(original_records[:, 3] != transformed_records[:, 3])


def test_a_only_and_b_only_mask_the_opposite_factor_on_both_sides():
    query_id = base.TRAIN_IDS[0]
    a_query = _prompt_ids([query_id], "query", condition="a_only")
    a_record = _prompt_ids([query_id], "record", condition="a_only")
    b_query = _prompt_ids([query_id], "query", condition="b_only")
    b_record = _prompt_ids([query_id], "record", condition="b_only")
    assert int(a_query[0, 3]) == base.QUERY_B_BASE
    assert int(a_record[0, 3]) == base.RECORD_B_BASE
    assert int(b_query[0, 2]) == base.QUERY_A_BASE
    assert int(b_record[0, 2]) == base.RECORD_A_BASE
    # The collapsed factor uses a training-seen value-0 token, not a new mask ID.


def test_factor_only_diagnostics_have_explicit_candidate_ambiguity():
    seen = base.make_program(random.Random(7), 4, base.TRAIN_IDS)
    # The full 32-pair training inventory has repeated A and B values; each
    # query along the path must therefore collide after either single-factor mask.
    assert all(count > 1 for count in _factor_ambiguity(seen, "a"))
    assert all(count > 1 for count in _factor_ambiguity(seen, "b"))


def test_paired_sign_test_counts_logical_programs_not_corruption_draws():
    result = _paired_sign_test(
        correct_predictions=[1, 2, 3, 4],
        corrupted_predictions=[-1, -1, 3, -1],
        gold=[1, 2, 3, 4],
    )
    assert result["correct_only_correct_programs"] == 3
    assert result["corrupted_only_correct_programs"] == 0
    assert result["discordant_logical_programs"] == 3
    assert result["one_sided_exact_sign_test_p"] == 1 / 8
    assert result["familywise_adjusted_alpha"] == 0.01 / (
        len(base.SEEDS) * len(base.EVAL_DEPTHS) * 2 * 2
    )

def test_positive_per_hop_diagnostics_keep_execution_and_binding_separate():
    programs = [{
        "path": [10, 11],
        "target": 60,
        "records": [(10, 6, 11), (11, 6, 60)],
    }]
    rows = [{
        "trace": [
            {"query_variable": 10, "top1_lhs_variable": 10, "predicted_next": 11},
            {"query_variable": 11, "top1_lhs_variable": 11, "predicted_next": 60},
        ]
    }]
    result = _per_hop_diagnostics(programs, rows, 2)
    assert [row["hop_execution_rate"] for row in result] == [1.0, 1.0]
    assert [row["query_identity_accuracy"] for row in result] == [1.0, 1.0]
    assert [row["record_lhs_accuracy"] for row in result] == [1.0, 1.0]
    assert [row["next_token_accuracy"] for row in result] == [1.0, 1.0]
