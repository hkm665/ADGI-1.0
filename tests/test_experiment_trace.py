import unittest

import torch

from scripts.experiment_trace import TRACE_STEPS, training_snapshot


class ExperimentTraceTests(unittest.TestCase):
    def test_trace_steps_cover_early_and_late_training(self):
        self.assertEqual(TRACE_STEPS[0], 1)
        self.assertEqual(TRACE_STEPS[-1], 1200)
        self.assertEqual(tuple(sorted(set(TRACE_STEPS))), TRACE_STEPS)

    def test_parameter_fingerprint_is_stable_and_complete(self):
        model = torch.nn.Linear(3, 2)
        loss = torch.tensor(0.75)
        grad_norm = torch.tensor(1.25)
        first = training_snapshot(model, 10, loss, grad_norm)
        second = training_snapshot(model, 10, loss, grad_norm)
        self.assertEqual(first, second)
        self.assertEqual(len(first["parameter_sha256_after_update"]), 64)
        self.assertEqual(first["step"], 10)
        self.assertAlmostEqual(first["loss_before_update"], 0.75)
        self.assertAlmostEqual(first["gradient_norm_before_clipping"], 1.25)
        self.assertGreater(first["parameter_l2_norm_after_update"], 0.0)


if __name__ == "__main__":
    unittest.main()
