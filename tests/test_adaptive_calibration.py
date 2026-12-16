import unittest

from adgi.adaptive_calibration import select_minimum_noninferior_depth


class AdaptiveCalibrationTests(unittest.TestCase):
    def test_selects_shallowest_noninferior_depth(self):
        rows = [
            {8: True, 16: True, 24: True, 48: True},
            {8: False, 16: True, 24: True, 48: True},
            {8: False, 16: True, 24: True, 48: True},
            {8: True, 16: True, 24: True, 48: True},
        ]
        report = select_minimum_noninferior_depth(rows, allowed_accuracy_drop=0.01)
        self.assertEqual(report.selected_depth, 16)
        self.assertAlmostEqual(report.baseline_accuracy, 1.0)
        self.assertAlmostEqual(report.selected_accuracy, 1.0)
        self.assertAlmostEqual(report.relative_layer_savings, 2 / 3)

    def test_falls_back_to_full_depth_when_shallow_exits_fail_gate(self):
        rows = [
            {8: False, 16: False, 24: False, 48: True},
            {8: False, 16: False, 24: True, 48: True},
            {8: False, 16: True, 24: True, 48: True},
        ]
        report = select_minimum_noninferior_depth(rows, allowed_accuracy_drop=0.0)
        self.assertEqual(report.selected_depth, 48)
        self.assertEqual(report.relative_layer_savings, 0.0)

    def test_evidence_use_noninferiority_can_block_a_shallow_exit(self):
        correctness = [
            {8: True, 16: True, 48: True},
            {8: True, 16: True, 48: True},
            {8: True, 16: True, 48: True},
        ]
        evidence_use = [
            {8: False, 16: True, 48: True},
            {8: True, 16: True, 48: True},
            {8: True, 16: True, 48: True},
        ]
        report = select_minimum_noninferior_depth(
            correctness,
            validation_evidence_use_correctness=evidence_use,
            allowed_accuracy_drop=0.0,
            allowed_evidence_use_drop=0.01,
        )
        self.assertEqual(report.selected_depth, 16)
        self.assertEqual(report.baseline_evidence_use_accuracy, 1.0)
        self.assertEqual(report.selected_evidence_use_accuracy, 1.0)

    def test_rejects_mismatched_depths_and_empty_validation(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            select_minimum_noninferior_depth([])
        with self.assertRaisesRegex(ValueError, "identical exit depths"):
            select_minimum_noninferior_depth([{8: True, 48: True}, {8: True, 24: True}])


if __name__ == "__main__":
    unittest.main()
