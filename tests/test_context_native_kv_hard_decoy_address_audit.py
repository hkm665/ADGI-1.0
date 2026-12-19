import random

import pytest

from scripts import context_factorized_disjoint_namespace_native_kv as base
from scripts.context_native_kv_hard_decoy_address_audit import (
    add_output_preserving_distractors,
    _hamming_one,
)


def test_hard_decoy_is_one_factor_neighbor_and_echoes_a_gold_next_value():
    program = base.make_program(random.Random(1729), 4, base.HELDOUT_IDS)
    original = list(program["records"])
    augmented = add_output_preserving_distractors(program, count=4, seed=2718)
    decoys = augmented["records"][len(original):]
    assert len(decoys) == 4
    expected_values = {
        program["path"][hop + 1]
        if hop + 1 < len(program["path"]) else program["target"]
        for hop in range(len(program["path"]))
    }
    assert all(rhs in expected_values for _lhs, _operator, rhs in decoys)
    assert any(_hamming_one(query, lhs) for lhs, _operator, _rhs in decoys
               for query in program["path"])
    assert augmented["hard_decoy_near_neighbor_count"] >= 1


def test_hard_decoys_preserve_all_gold_records_path_and_target():
    program = base.make_program(random.Random(31415), 8, base.HELDOUT_IDS)
    augmented = add_output_preserving_distractors(program, count=16, seed=42424)
    assert augmented["records"][:len(program["records"])] == program["records"]
    assert augmented["path"] == program["path"]
    assert augmented["target"] == program["target"]
    assert len({row[0] for row in augmented["records"]}) == len(augmented["records"])


def test_hard_decoy_rejects_inventory_overflow():
    program = base.make_program(random.Random(65537), 8, base.HELDOUT_IDS)
    with pytest.raises(ValueError):
        add_output_preserving_distractors(program, count=1000, seed=1)


def test_one_step_smoke_emits_per_hop_gates_and_both_negative_controls():
    from scripts.context_native_kv_hard_decoy_address_audit import run

    result = run(steps=1, seeds=[1729], depths=[1], programs_per_depth=2)
    assert result["experiment"] == "native_kv_hard_decoy_address_audit"
    assert len(result["seeds"]) == 1
    for mode in result["seeds"][0]["modes"]:
        assert {row["condition"] for row in mode["conditions"]} == {
            "clean", "hard_collision_4", "hard_collision_8",
            "hard_collision_16", "hard_collision_32",
        }
        assert {row["control"] for row in mode["negative_controls"]} == {
            "query_side_only", "record_side_only"
        }
    assert any("lhs_retrieval_accuracy" in key for key in result["acceptance_gates"])


def test_depth_one_can_fill_32_output_preserving_decoys_from_finite_inventory():
    program = base.make_program(random.Random(101), 1, base.HELDOUT_IDS)
    augmented = add_output_preserving_distractors(program, count=32, seed=202)
    decoys = augmented["records"][len(program["records"]):]
    assert len(decoys) == 32
    assert augmented["hard_decoy_near_neighbor_count"] < 32
    expected_values = {
        program["path"][hop + 1]
        if hop + 1 < len(program["path"]) else program["target"]
        for hop in range(len(program["path"]))
    }
    assert all(row[2] in expected_values for row in decoys)
