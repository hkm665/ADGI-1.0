import unittest

from scripts.context_44_symbol_pointer_copy_factorial import (
    ALL_KEYS, ARMS, EXCLUDED_PAIRS, HELDOUT_KEYS, HELDOUT_PAIRS,
    PRIMARY_ARM, ARMS, TRAIN_KEYS, TRAIN_PAIRS,
    _binomial_upper_tail, _derangement, _protocol_audit, build_seed_data,
    run,
)


class Frozen44SymbolPointerCopyProtocolTests(unittest.TestCase):
    def test_exact_frozen_pair_split_and_inventory_sizes(self):
        self.assertEqual(EXCLUDED_PAIRS, ((0, 0), (1, 1), (2, 2), (3, 3)))
        self.assertEqual(HELDOUT_PAIRS, (
            (0, 4), (0, 5), (1, 5), (1, 6), (2, 6), (2, 7),
            (3, 0), (3, 7), (4, 0), (4, 1), (5, 1), (5, 2),
        ))
        self.assertEqual(len(TRAIN_PAIRS), 32)
        self.assertEqual(len(HELDOUT_PAIRS), 12)
        self.assertEqual(len(TRAIN_KEYS), 96)
        self.assertEqual(len(HELDOUT_KEYS), 36)
        self.assertEqual(len(ALL_KEYS), 132)
        self.assertEqual(len(ARMS), 12)

    def test_protocol_audit_proves_factor_coverage_and_sidecar_isolation(self):
        audit = _protocol_audit(build_seed_data(1729))
        self.assertTrue(all(audit.values()), audit)

    def test_seed_rhs_values_are_unique_and_heldout_values_never_enter_train(self):
        data = build_seed_data(2718)
        train_values = {data["rhs_map"][key] for key in TRAIN_KEYS}
        heldout_values = {data["rhs_map"][key] for key in HELDOUT_KEYS}
        self.assertEqual(len(data["rhs_map"]), 132)
        self.assertEqual(len(set(data["rhs_map"].values())), 132)
        self.assertEqual(len(train_values), 96)
        self.assertEqual(len(heldout_values), 36)
        self.assertTrue(train_values.isdisjoint(heldout_values))

    def test_derangement_has_no_fixed_points(self):
        import random
        mapping = _derangement(random.Random(99), range(132))
        self.assertEqual(set(mapping), set(range(132)))
        self.assertTrue(all(key != value for key, value in mapping.items()))

    def test_preregistered_negative_control_thresholds(self):
        self.assertLess(_binomial_upper_tail(3, 36, 1 / 132), 0.01)
        self.assertGreater(_binomial_upper_tail(2, 36, 1 / 132), 0.01)
        self.assertLess(_binomial_upper_tail(20, 36, 1 / 3), 0.01)
        self.assertGreater(_binomial_upper_tail(19, 36, 1 / 3), 0.01)

    def test_two_step_smoke_executes_pointer_copy_and_both_controls(self):
        result = run(steps=2, seeds=(1729,), arms=(PRIMARY_ARM,))
        self.assertEqual(result["protocol"]["train_records"], 96)
        self.assertEqual(result["protocol"]["heldout_records"], 36)
        self.assertEqual(result["protocol"]["candidate_records"], 132)
        row = result["per_seed"][0]["arms"][0]
        self.assertEqual(row["unseen"]["query_count"], 36)
        self.assertEqual(row["unseen"]["candidate_count"], 132)
        self.assertTrue(row["controls"]["candidate_row_permutation"]["passed"])
        self.assertTrue(row["controls"]["record_value_derangement"]["passed"])
        self.assertTrue(row["training"]["per_optimizer_step_train_only_audit"])
        self.assertTrue(result["acceptance_gates"]["all_arms_share_paired_model_initialization_per_seed"])
        self.assertTrue(result["acceptance_gates"]["all_arms_share_paired_training_schedule_per_seed"])
        self.assertTrue(result["acceptance_gates"]["address_copy_top1_equivalence_all_arms_all_seeds"])
        self.assertEqual(len(result["label_shuffle_negative_control"][0]["unseen"]["rows"]), 36)

    def test_all_twelve_factorial_arms_execute_with_both_controls(self):
        result = run(steps=1, seeds=(1729,), arms=ARMS)
        self.assertEqual(len(result["per_seed"][0]["arms"]), 12)
        self.assertTrue(result["acceptance_gates"]["candidate_row_permutation_positive_control_all_arms_all_seeds"])
        self.assertTrue(result["acceptance_gates"]["record_value_derangement_address_invariance_all_arms_all_seeds"])
        self.assertTrue(result["acceptance_gates"]["address_copy_top1_equivalence_all_arms_all_seeds"])


if __name__ == "__main__":
    unittest.main()
