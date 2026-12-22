import unittest

import torch

from scripts.native_transformer_parent_update_predictive_diagnostics import (
    attach_validation_effect,
    per_example_validation_metrics,
)


class PerExampleValidationDiagnosticsTests(unittest.TestCase):
    def test_per_example_loss_accuracy_and_margin(self):
        logits = torch.tensor([[[0.0, 3.0, 1.0], [0.0, 0.0, 0.0]], [[4.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
        labels = torch.tensor([[0, 1], [0, 1]])
        result = per_example_validation_metrics(logits, labels)
        self.assertEqual(result["per_example_accuracy"], [1.0, 0.0])
        self.assertGreater(result["per_example_margin"][0], 0.0)
        self.assertLess(result["per_example_margin"][1], 0.0)
        self.assertGreater(result["per_example_loss"][1], result["per_example_loss"][0])

    def test_every_example_must_have_a_target(self):
        logits = torch.zeros((2, 1, 3))
        labels = torch.tensor([[0, -100], [0, 1]])
        with self.assertRaises(ValueError):
            per_example_validation_metrics(logits, labels)

    def test_skip_step_has_zero_per_example_effect(self):
        before = {
            "aggregate": {"loss": 1.0, "accuracy": 0.5},
            "per_example_loss": [1.0, 2.0],
            "per_example_accuracy": [1.0, 0.0],
            "per_example_margin": [0.2, -0.3],
        }
        after = {
            "aggregate": {"loss": 1.0, "accuracy": 0.5},
            "per_example_loss": [1.0, 2.0],
            "per_example_accuracy": [1.0, 0.0],
            "per_example_margin": [0.2, -0.3],
        }
        step = attach_validation_effect({"update": 254, "skipped": True}, before, after)
        self.assertEqual(step["per_example_loss_before"], [1.0, 2.0])
        self.assertEqual(step["per_example_accuracy_before"], [1.0, 0.0])
        self.assertEqual(step["per_example_margin_before"], [0.2, -0.3])
        self.assertEqual(step["per_example_loss_after"], [1.0, 2.0])
        self.assertEqual(step["per_example_accuracy_after"], [1.0, 0.0])
        self.assertEqual(step["per_example_margin_after"], [0.2, -0.3])
        self.assertEqual(step["per_example_loss_delta"], [0.0, 0.0])
        self.assertEqual(step["per_example_accuracy_delta"], [0.0, 0.0])
        self.assertEqual(step["per_example_margin_delta"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
