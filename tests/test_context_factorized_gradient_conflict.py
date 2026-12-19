import unittest

import torch

from scripts.context_factorized_gradient_conflict import (
    _vector_metrics,
    run,
)


class FactorizedGradientConflictTests(unittest.TestCase):
    def test_vector_metrics_identifies_aligned_orthogonal_and_conflicting_gradients(self):
        main = torch.tensor([1.0, 0.0])
        self.assertAlmostEqual(_vector_metrics(main, torch.tensor([2.0, 0.0]))["cosine_similarity"], 1.0)
        self.assertAlmostEqual(_vector_metrics(main, torch.tensor([0.0, 3.0]))["cosine_similarity"], 0.0)
        conflicting = _vector_metrics(main, torch.tensor([-1.0, 0.0]))
        self.assertAlmostEqual(conflicting["cosine_similarity"], -1.0)
        self.assertTrue(conflicting["conflicting_direction"])

    def test_small_run_emits_initial_and_trained_layerwise_diagnostics(self):
        result = run(steps=2, seeds=(1729,))
        self.assertEqual(result["per_seed"][0]["steps"], 2)
        for stage in ("initial_gradient_diagnostic", "trained_gradient_diagnostic"):
            diagnostic = result["per_seed"][0][stage]
            self.assertIn("combined_auxiliary_vs_main", diagnostic)
            self.assertIn("per_parameter_group", diagnostic)
            self.assertGreater(diagnostic["shared_trainable_parameter_count"], 0)
            self.assertIn("token_embedding", diagnostic["per_parameter_group"])
        self.assertFalse(result["treatment"]["gradient_protection_applied"])


if __name__ == "__main__":
    unittest.main()
