import unittest

import torch

from scripts.native_transformer_growth_stage_a_timing import (
    STAGE_A_SCHEDULES,
    clip_optimizer_gradients,
    parameter_update,
    validate_total_updates,
)


class StageATimingDiagnosticsTests(unittest.TestCase):
    def test_schedule_has_one_four_and_eight_stage_a_updates(self):
        self.assertEqual(STAGE_A_SCHEDULES, (1, 4, 8))

    def test_total_update_budget_is_configurable_but_must_leave_stage_b(self):
        self.assertEqual(validate_total_updates(64), 64)
        with self.assertRaises(ValueError):
            validate_total_updates(8)

    def test_optimizer_gradient_clipping_uses_all_parameters_jointly(self):
        parent = torch.nn.Parameter(torch.zeros(2))
        new_output = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.SGD([parent, new_output], lr=0.1)
        parent.grad = torch.tensor([3.0, 4.0])
        new_output.grad = torch.tensor([0.0, 12.0])

        total_norm_before_clip = clip_optimizer_gradients(optimizer, max_norm=1.0)

        self.assertAlmostEqual(total_norm_before_clip, 13.0, places=6)
        combined_norm_after_clip = torch.sqrt(parent.grad.square().sum() + new_output.grad.square().sum())
        self.assertAlmostEqual(float(combined_norm_after_clip), 1.0, places=6)

    def test_parameter_update_reports_absolute_and_relative_change(self):
        before = torch.tensor([3.0, 4.0])
        after = torch.tensor([3.3, 4.4])
        result = parameter_update(before, after)
        self.assertAlmostEqual(result["parameter_norm_before"], 5.0, places=6)
        self.assertAlmostEqual(result["parameter_norm_after"], 5.5, places=6)
        self.assertAlmostEqual(result["update_l2"], 0.5, places=6)
        self.assertAlmostEqual(result["relative_update"], 0.1, places=6)

    def test_zero_norm_parameter_uses_finite_relative_update(self):
        result = parameter_update(torch.zeros(2), torch.tensor([1e-4, 0.0]))
        self.assertIsNone(result["relative_update"])
        self.assertFalse(result["relative_update_defined"])
        self.assertGreater(result["update_l2"], 0.0)


if __name__ == "__main__":
    unittest.main()
