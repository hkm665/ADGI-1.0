import unittest

from scripts.context_pr261_balanced_injective_kv_control import (
    _build_mismatch_address_map,
    base,
)


class FullAddressMismatchTests(unittest.TestCase):
    def test_mapping_is_injective_outside_inventory_and_changes_both_factors(self):
        heldout = {tuple(map(int, pair)) for pair in base.HELDOUT_PAIRS}
        expected_symbols = {int(x) for x in base.HELDOUT_IDS}
        for seed in base.SEEDS:
            mapping = _build_mismatch_address_map(seed)
            self.assertEqual(set(mapping), expected_symbols)
            mapped = list(mapping.values())
            self.assertEqual(len(mapped), len(set(mapped)))
            for symbol_id, pair in mapping.items():
                original = base._factor_pair(symbol_id)
                self.assertNotIn(pair, heldout)
                self.assertNotEqual(pair[0], original[0])
                self.assertNotEqual(pair[1], original[1])

    def test_mapping_is_deterministic_for_same_seed(self):
        for seed in base.SEEDS:
            self.assertEqual(
                _build_mismatch_address_map(seed),
                _build_mismatch_address_map(seed),
            )


if __name__ == "__main__":
    unittest.main()
