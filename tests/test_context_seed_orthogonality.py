import unittest

from scripts.context_seed_orthogonality_diagnostic import (
    run_cell, summarize_factorial_outcomes,
)


class ContextSeedOrthogonalityTests(unittest.TestCase):

    def test_summary_identifies_initialization_stall_not_data_order_effect(self):
        rows = [
            {"init_seed": 1729, "data_seed": 1729, "evaluation": {"accuracy": 1.0}},
            {"init_seed": 1729, "data_seed": 42424, "evaluation": {"accuracy": 1.0}},
            {"init_seed": 65537, "data_seed": 1729, "evaluation": {"accuracy": 0.5}},
            {"init_seed": 65537, "data_seed": 42424, "evaluation": {"accuracy": 0.5}},
        ]
        canonical = {
            "grouped": [
                {"init_seed": 65537, "data_seed": 1729, "evaluation": {"accuracy": 0.5}},
                {"init_seed": 65537, "data_seed": 42424, "evaluation": {"accuracy": 0.5}},
            ],
            "interleaved": [
                {"init_seed": 65537, "data_seed": 1729, "evaluation": {"accuracy": 0.5}},
                {"init_seed": 65537, "data_seed": 42424, "evaluation": {"accuracy": 0.5}},
            ],
        }
        summary = summarize_factorial_outcomes(rows, canonical)
        self.assertEqual(summary["initialization_stalled_seeds"], [65537])
        self.assertEqual(summary["initialization_robust_seeds"], [1729])
        self.assertTrue(summary["initialization_specific_stall"])
        self.assertFalse(summary["data_order_changes_outcome"])
        self.assertFalse(summary["canonical_batch_order_changes_outcome"])
        self.assertFalse(summary["canonical_batch_order_rescues_any_stalled_cell"])


    def test_healthy_initialization_does_not_count_as_stalled_cell_rescue(self):
        rows = [
            {"init_seed": 1729, "data_seed": 1729, "evaluation": {"accuracy": 1.0}},
            {"init_seed": 65537, "data_seed": 1729, "evaluation": {"accuracy": 0.5}},
        ]
        canonical = {
            "grouped": [
                {"init_seed": 1729, "data_seed": 1729, "evaluation": {"accuracy": 1.0}},
                {"init_seed": 65537, "data_seed": 1729, "evaluation": {"accuracy": 0.5}},
            ]
        }
        summary = summarize_factorial_outcomes(rows, canonical)
        self.assertTrue(summary["initialization_specific_stall"])
        self.assertFalse(summary["canonical_batch_order_rescues_any_stalled_cell"])

    def test_summary_detects_data_order_interaction(self):
        rows = [
            {"init_seed": 65537, "data_seed": 1729, "evaluation": {"accuracy": 1.0}},
            {"init_seed": 65537, "data_seed": 42424, "evaluation": {"accuracy": 0.5}},
        ]
        summary = summarize_factorial_outcomes(rows, {})
        self.assertTrue(summary["data_order_changes_outcome"])
        self.assertFalse(summary["initialization_specific_stall"])

    def test_initialization_and_data_order_seeds_are_independent(self):
        first = run_cell(1729, 1729, steps=2, capture_trace=False)
        changed_data = run_cell(1729, 65537, steps=2, capture_trace=False)
        changed_init = run_cell(65537, 1729, steps=2, capture_trace=False)

        self.assertEqual(
            first["initial_parameter_sha256"],
            changed_data["initial_parameter_sha256"],
        )
        self.assertNotEqual(
            first["first_batch_targets"],
            changed_data["first_batch_targets"],
        )
        self.assertEqual(
            first["first_batch_targets"],
            changed_init["first_batch_targets"],
        )
        self.assertNotEqual(
            first["initial_parameter_sha256"],
            changed_init["initial_parameter_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
