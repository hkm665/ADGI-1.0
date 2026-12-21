import unittest

import torch

from scripts.native_transformer_growth_stage_a_timing import (
    STAGE_A_SCHEDULES,
    parameter_update,
)


class StageATimingDiagnosticsTests(unittest.TestCase):
    def test_schedule_has_one_four_and_eight_stage_a_updates(self):
        self.assertEqual(STAGE_A_SCHEDULES, (1, 4, 8))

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
