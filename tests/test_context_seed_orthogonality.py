import unittest

from scripts.context_seed_orthogonality_diagnostic import run_cell


class ContextSeedOrthogonalityTests(unittest.TestCase):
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
