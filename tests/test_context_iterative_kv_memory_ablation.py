import random
import unittest

import torch

from scripts.context_multihop_variable_binding_experiment import SEEDS, make_program
from scripts.context_iterative_kv_memory_ablation import (
    DRAWS, _exact_binomial_upper_tail, _paired_memory_test,
    derange_lhs, derange_rhs, run,
)


class IterativeKVMemoryAblationTests(unittest.TestCase):
    def test_rhs_derangement_preserves_addresses_query_and_gold(self):
        program = make_program(random.Random(101), 4)
        changed, mapping = derange_rhs(program, seed=711)
        self.assertEqual(changed["query_variable"], program["query_variable"])
        self.assertEqual(changed["target"], program["target"])
        self.assertEqual([x[0] for x in changed["records"]], [x[0] for x in program["records"]])
        self.assertEqual([x[1] for x in changed["records"]], [x[1] for x in program["records"]])
        self.assertTrue(all(k != v for k, v in mapping.items()))
        self.assertEqual(set(mapping), set(mapping.values()))
        self.assertTrue(all(a[2] != b[2] for a, b in zip(program["records"], changed["records"])))

    def test_lhs_derangement_preserves_values_query_and_gold(self):
        program = make_program(random.Random(102), 4)
        changed, mapping = derange_lhs(program, seed=712)
        self.assertEqual(changed["query_variable"], program["query_variable"])
        self.assertEqual(changed["target"], program["target"])
        self.assertEqual([x[2] for x in changed["records"]], [x[2] for x in program["records"]])
        self.assertEqual([x[1] for x in changed["records"]], [x[1] for x in program["records"]])
        self.assertTrue(all(k != v for k, v in mapping.items()))
        self.assertEqual(set(mapping), set(mapping.values()))
        self.assertTrue(all(a[0] != b[0] for a, b in zip(program["records"], changed["records"])))

    def test_corruption_draws_are_reproducible_but_not_identical(self):
        program = make_program(random.Random(103), 3)
        first = [derange_rhs(program, seed=900 + draw)[1] for draw in range(DRAWS)]
        second = [derange_rhs(program, seed=900 + draw)[1] for draw in range(DRAWS)]
        self.assertEqual(first, second)
        self.assertGreater(len({tuple(sorted(x.items())) for x in first}), 1)

    def test_exact_sign_test_uses_only_discordant_logical_programs(self):
        result = _paired_memory_test(
            correct_predictions=[1, 2, 3, 4, 1],
            corrupted_predictions=[0, 0, 3, 0, 0],
            gold=[1, 2, 3, 4, 1],
        )
        self.assertEqual(result["correct_memory_only_correct"], 4)
        self.assertEqual(result["corrupted_memory_only_correct"], 0)
        self.assertEqual(result["discordant_programs"], 4)
        self.assertAlmostEqual(result["one_sided_exact_sign_test_p"], 1 / 16)
        self.assertAlmostEqual(_exact_binomial_upper_tail(4, 4), 1 / 16)

    def test_small_smoke_emits_seed_and_draw_diagnostics(self):
        torch.set_num_threads(1)
        result = run(
            steps=2,
            seeds=[SEEDS[0]],
            depths=[1],
            programs_per_depth=2,
            draws=2,
        )
        self.assertIn("failed_acceptance_gates", result)
        self.assertTrue(result["protocol"]["memory_reliance_gates_are_stratified_by_seed_and_depth"])
        self.assertTrue(result["protocol"]["pooled_seed_aggregates_are_descriptive_only"])
        self.assertEqual(result["protocol"]["planned_full_matrix_comparisons"], 120)
        seed = result["per_seed"][0]
        self.assertEqual(seed["depth_results"][0]["rhs_derangement"]["draw_count"], 2)
        self.assertEqual(len(seed["depth_results"][0]["rhs_derangement"]["per_draw_accuracy"]), 2)
        self.assertEqual(len(seed["depth_results"][0]["lhs_derangement"]["corruption_fingerprints"]), 2)
        self.assertEqual(seed["seed_aggregate"]["logical_program_count"], 2)


if __name__ == "__main__":
    unittest.main()
