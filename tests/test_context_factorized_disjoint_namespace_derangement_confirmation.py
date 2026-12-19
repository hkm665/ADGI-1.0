"""Contracts for per-program factor-address derangement controls."""
import random
import unittest

import torch

from scripts import context_factorized_disjoint_namespace_native_kv as base
from scripts import context_factorized_disjoint_namespace_derangement_confirmation as experiment


class FactorAddressDerangementTests(unittest.TestCase):
    def make_program(self):
        rng = random.Random(901)
        return base.make_program(rng, 4, base.HELDOUT_IDS)

    def test_derangement_is_bijective_and_has_no_fixed_points_per_a(self):
        mapping = experiment.make_record_b_derangement(
            self.make_program(), seed=1729, mode="fixed_identity"
        )
        self.assertEqual(
            len(mapping),
            base.FACTOR_A_VALUES * base.FACTOR_B_VALUES,
        )
        for a in range(base.FACTOR_A_VALUES):
            values = [mapping[(a, b)] for b in range(base.FACTOR_B_VALUES)]
            self.assertEqual(sorted(values), list(range(base.FACTOR_B_VALUES)))
            self.assertTrue(
                all(mapping[(a, b)] != b for b in range(base.FACTOR_B_VALUES))
            )

    def test_derangement_is_deterministic_for_program_seed_and_mode(self):
        program = self.make_program()
        first = experiment.make_record_b_derangement(
            program, seed=1729, mode="fixed_identity"
        )
        second = experiment.make_record_b_derangement(
            program, seed=1729, mode="fixed_identity"
        )
        self.assertEqual(first, second)
        other_seed = experiment.make_record_b_derangement(
            program, seed=2718, mode="fixed_identity"
        )
        self.assertNotEqual(first, other_seed)

    def test_record_factor_changes_but_query_encoding_is_untouched(self):
        program = self.make_program()
        mapping = experiment.make_record_b_derangement(
            program, seed=1729, mode="shared_learnable"
        )
        symbol = program["query_variable"]
        query_original = base._prompt_ids([symbol], "query")
        query_deranged = experiment.prompt_ids_with_derangement(
            [symbol], "query", mapping
        )
        record_original = base._prompt_ids([symbol], "record")
        record_deranged = experiment.prompt_ids_with_derangement(
            [symbol], "record", mapping
        )
        self.assertTrue(torch.equal(query_original, query_deranged))
        self.assertEqual(
            int(record_deranged[0, 3]),
            base.RECORD_B_BASE
            + mapping[base._factor_pair(symbol)],
        )
        self.assertNotEqual(int(record_original[0, 3]), int(record_deranged[0, 3]))
        self.assertNotEqual(
            set(query_deranged[0, 2:].tolist()),
            set(record_deranged[0, 2:].tolist()),
        )

    def test_batch_key_is_invariant_to_record_order(self):
        program = self.make_program()
        reversed_program = dict(program)
        reversed_program["records"] = list(reversed(program["records"]))
        self.assertEqual(
            experiment.program_batch_key([program]),
            experiment.program_batch_key([reversed_program]),
        )

    def test_exact_binomial_lower_tail(self):
        self.assertAlmostEqual(
            experiment.exact_binomial_lower_tail(0, 10), 1 / 1024
        )
        self.assertGreater(
            experiment.exact_binomial_lower_tail(5, 10), 0.5
        )
        for trials in (1, 10, 100, 1000):
            self.assertEqual(
                experiment.exact_binomial_lower_tail(trials, trials), 1.0
            )
        for successes in (0, 1, 5, 9, 10):
            probability = experiment.exact_binomial_lower_tail(successes, 10)
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
