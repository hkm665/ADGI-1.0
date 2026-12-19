import random

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base
from scripts.context_factorized_disjoint_namespace_native_kv_v2 import (
    _derange_record_values,
    _value_derangement_map,
)


def test_rhs_value_derangement_is_bijective_and_has_no_fixed_points():
    universe = tuple(base.TRAIN_IDS)
    mapping = _value_derangement_map(universe)
    expected = set(universe) | set(base.CONSTANT_IDS)
    assert set(mapping) == expected
    assert set(mapping.values()) == expected
    assert all(source != target for source, target in mapping.items())


def test_rhs_value_derangement_preserves_query_lhs_and_gold_but_changes_every_rhs():
    program = base.make_program(random.Random(1729), 4, base.TRAIN_IDS)
    corrupted = _derange_record_values(program)

    assert corrupted["query_variable"] == program["query_variable"]
    assert corrupted["target"] == program["target"]
    assert corrupted["path"] == program["path"]
    assert [row[:2] for row in corrupted["records"]] == [
        row[:2] for row in program["records"]
    ]
    assert all(
        old[2] != new[2]
        for old, new in zip(program["records"], corrupted["records"])
    )


def test_rhs_derangement_is_deterministic_for_seen_and_heldout_inventories():
    for ids in (base.TRAIN_IDS, base.HELDOUT_IDS):
        program = base.make_program(random.Random(2718), 3, ids)
        first = _derange_record_values(program)
        second = _derange_record_values(program)
        assert first["records"] == second["records"]
        assert len({row[0] for row in first["records"]}) == len(ids)


def test_value_derangement_rejects_rhs_outside_inventory():
    program = base.make_program(random.Random(31415), 2, base.TRAIN_IDS)
    broken = dict(program)
    broken["records"] = list(program["records"])
    lhs, op, _ = broken["records"][0]
    broken["records"][0] = (lhs, op, 999)
    try:
        _derange_record_values(broken)
    except ValueError as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("out-of-inventory RHS must be rejected")
