import random

import pytest

from scripts import context_factorized_disjoint_namespace_native_kv as base
from scripts.context_native_kv_adversarial_address_interference import (
    add_distractors,
    near_neighbor_ids,
    _hamming_one,
)


def test_near_neighbor_relation_uses_exactly_one_factor():
    symbols = tuple(base.TRAIN_IDS) + tuple(base.HELDOUT_IDS)
    for left in symbols:
        for right in symbols:
            if left != right:
                assert _hamming_one(left, right) == (
                    sum(a != b for a, b in zip(base._factor_pair(left), base._factor_pair(right))) == 1
                )


def test_near_neighbor_candidates_exclude_all_gold_path_addresses():
    program = base.make_program(random.Random(1729), 4, base.HELDOUT_IDS)
    excluded = set(program["path"])
    neighbors = near_neighbor_ids(program["path"], excluded=excluded)
    assert excluded.isdisjoint(neighbors)
    assert all(
        any(_hamming_one(query, candidate) for query in program["path"])
        for candidate in neighbors
    )


def test_distractor_insertion_preserves_gold_records_path_and_target():
    program = base.make_program(random.Random(2718), 4, base.HELDOUT_IDS)
    original_records = list(program["records"])
    augmented = add_distractors(program, count=8, seed=31415)
    assert augmented["path"] == program["path"]
    assert augmented["target"] == program["target"]
    assert augmented["records"][:len(original_records)] == original_records
    assert len(augmented["records"]) == len(original_records) + 8
    assert len({row[0] for row in augmented["records"]}) == len(augmented["records"])


def test_distractor_rhs_is_not_forced_to_equal_gold_target():
    program = base.make_program(random.Random(42424), 3, base.HELDOUT_IDS)
    augmented = add_distractors(program, count=4, seed=65537)
    decoys = augmented["records"][len(program["records"]):]
    assert all(row[2] != program["target"] for row in decoys)


def test_requested_distractor_count_is_bounded_by_unique_address_inventory():
    program = base.make_program(random.Random(1729), 8, base.HELDOUT_IDS)
    with pytest.raises(ValueError):
        add_distractors(program, count=1000, seed=1729)


def test_zero_distractors_is_exact_identity_copy():
    program = base.make_program(random.Random(31415), 2, base.HELDOUT_IDS)
    result = add_distractors(program, count=0, seed=1)
    assert result == program
    assert result is not program


def test_one_step_smoke_emits_all_interference_conditions_and_seed_depth_rows():
    from scripts.context_native_kv_adversarial_address_interference import run

    result = run(steps=1, seeds=[1729], depths=[1], programs_per_depth=2)
    assert result["experiment"] == "native_kv_adversarial_address_interference"
    assert len(result["seeds"]) == 1
    assert {row["condition"] for row in result["seeds"][0]["modes"][0]["conditions"]} == {
        "clean", "near_neighbor_4", "mixed_8", "mixed_16", "mixed_32"
    }
    assert len(result["acceptance_gates"]) == 10
    for mode in result["seeds"][0]["modes"]:
        for condition in mode["conditions"]:
            assert len(condition["depths"]) == 1
            assert condition["depths"][0]["program_count"] == 2


def test_near_only_mode_uses_only_one_factor_neighbors():
    program = base.make_program(random.Random(31415), 3, base.HELDOUT_IDS)
    augmented = add_distractors(
        program, count=4, seed=2718, near_only=True
    )
    decoys = augmented["records"][len(program["records"]):]
    assert len(decoys) == 4
    assert all(
        any(_hamming_one(query, row[0]) for query in program["path"])
        for row in decoys
    )


def test_mean_returns_none_for_empty_iterables_and_generators():
    from scripts.context_native_kv_adversarial_address_interference import _mean

    assert _mean([]) is None
    assert _mean(iter(())) is None
    assert _mean(iter([0.25, 0.75])) == 0.5
