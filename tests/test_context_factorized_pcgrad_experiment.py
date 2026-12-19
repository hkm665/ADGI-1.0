import unittest

import torch

from scripts.context_factorized_pcgrad_experiment import pcgrad_combine, run


class FactorizedPCGradTests(unittest.TestCase):
    def test_pcgrad_preserves_main_gradient_descent_direction(self):
        main = torch.tensor([1.0, 0.0])
        auxiliary = torch.tensor([-2.0, 3.0])
        combined, conflict, cosine = pcgrad_combine(main, auxiliary)
        self.assertTrue(conflict)
        self.assertLess(cosine, 0.0)
        self.assertAlmostEqual(float(torch.dot(main, combined)), float(torch.dot(main, main)), places=6)
        self.assertAlmostEqual(float(combined[0]), 1.0, places=6)

    def test_aligned_auxiliary_gradient_is_not_projected(self):
        main = torch.tensor([1.0, 0.0])
        auxiliary = torch.tensor([2.0, 3.0])
        combined, conflict, cosine = pcgrad_combine(main, auxiliary)
        self.assertFalse(conflict)
        self.assertGreater(cosine, 0.0)
        self.assertTrue(torch.equal(combined, main + auxiliary))

    def test_small_paired_run_reports_three_arms_and_schedule_identity(self):
        result = run(steps=2, seeds=(1729,))
        row = result["per_seed"][0]
        self.assertTrue(row["initialization_identical"])
        self.assertTrue(row["training_schedules_identical"])
        self.assertIn("heldout", row["pcgrad"])
        self.assertIn("paired_joint_accuracy_delta_pcgrad_vs_raw", row)
        self.assertIn("failed_acceptance_gates", result)


if __name__ == "__main__":
    unittest.main()
