"""Tests for calibration-gated adaptive compute decisions."""
import unittest

from adgi.adaptive_compute import (
    AdaptiveComputeCalibration,
    AdaptiveComputePolicy,
    AdaptiveComputeSignals,
)


class AdaptiveComputePolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = AdaptiveComputePolicy()
        self.easy = AdaptiveComputeSignals(
            task_complexity=0.10,
            prediction_uncertainty=0.05,
            prediction_stability=0.98,
            representation_convergence=0.97,
            evidence_sufficiency=0.95,
            answerability=0.99,
            budget_remaining_fraction=0.80,
        )
        self.fingerprint = "f" * 64
        self.calibration = AdaptiveComputeCalibration(
            model_fingerprint=self.fingerprint,
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.995, 24: 0.997, 32: 0.998, 40: 0.999, 48: 1.0},
            max_quality_regression=0.01,
        )

    def test_no_calibration_disables_early_exit(self):
        decision = self.policy.decide(16, self.easy, model_fingerprint=self.fingerprint)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.next_layer_end, 24)
        self.assertEqual(decision.reason, "no_calibration_use_full_depth")

    def test_matched_calibration_allows_stable_early_exit(self):
        decision = self.policy.decide(
            16, self.easy, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.action, "halt_early")
        self.assertIsNone(decision.next_layer_end)
        self.assertEqual(decision.calibration_attestation_sha256, "d" * 64)

    def test_model_mismatch_disables_early_exit(self):
        decision = self.policy.decide(
            16, self.easy, model_fingerprint="e" * 64,
            calibration=self.calibration,
        )
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.reason, "calibration_missing_mismatched_or_quality_regression")

    def test_quality_regression_disables_early_exit(self):
        poor = AdaptiveComputeCalibration(
            model_fingerprint=self.fingerprint,
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.80, 48: 1.0},
            max_quality_regression=0.01,
        )
        decision = self.policy.decide(
            16, self.easy, model_fingerprint=self.fingerprint, calibration=poor,
        )
        self.assertEqual(decision.action, "continue")

    def test_complexity_increases_required_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "task_complexity": 0.55}
        )
        decision = self.policy.decide(
            16, signals, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.required_minimum_depth, 32)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.next_layer_end, 24)

    def test_high_complexity_requires_full_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "task_complexity": 0.95}
        )
        decision = self.policy.decide(
            40, signals, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.required_minimum_depth, 48)
        self.assertEqual(decision.action, "continue")

    def test_minimum_depth_is_a_hard_floor(self):
        policy = AdaptiveComputePolicy(minimum_layers=24)
        decision = policy.decide(
            16, self.easy, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.required_minimum_depth, 24)
        self.assertEqual(decision.action, "continue")

    def test_task_complexity_threshold_blocks_early_exit(self):
        policy = AdaptiveComputePolicy(max_task_complexity=0.20)
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "task_complexity": 0.30}
        )
        decision = policy.decide(
            24, signals, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.required_minimum_depth, 24)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.reason, "convergence_signals_not_sufficient")

    def test_conflict_forces_full_depth_and_qualification(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "unresolved_conflict": True}
        )
        decision = self.policy.decide(
            16, signals, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.required_minimum_depth, 48)
        self.assertTrue(decision.requires_abstention_or_qualification)

    def test_insufficient_evidence_forces_full_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "evidence_sufficiency": 0.20}
        )
        decision = self.policy.decide(
            24, signals, model_fingerprint=self.fingerprint,
            calibration=self.calibration,
        )
        self.assertEqual(decision.required_minimum_depth, 48)

    def test_out_of_distribution_and_high_stakes_force_full_depth(self):
        for changes in ({"out_of_distribution": True}, {"high_stakes_precision": True}):
            signals = AdaptiveComputeSignals(**{**self.easy.__dict__, **changes})
            decision = self.policy.decide(
                32, signals, model_fingerprint=self.fingerprint,
                calibration=self.calibration,
            )
            self.assertEqual(decision.required_minimum_depth, 48)

    def test_budget_exhaustion_halts_and_marks_incomplete_result(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "budget_remaining_fraction": 0.0}
        )
        decision = self.policy.decide(8, signals)
        self.assertEqual(decision.action, "halt_budget")
        self.assertTrue(decision.requires_abstention_or_qualification)

    def test_maximum_depth_always_halts(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "prediction_stability": 0.10}
        )
        decision = self.policy.decide(48, signals)
        self.assertEqual(decision.action, "halt_max_depth")

    def test_physical_base_cannot_be_changed(self):
        with self.assertRaisesRegex(ValueError, "fixed at exactly 48"):
            AdaptiveComputePolicy(max_layers=80)
        for invalid in (48.0, True):
            with self.subTest(max_layers=invalid):
                with self.assertRaisesRegex(ValueError, "max_layers must be a positive integer"):
                    AdaptiveComputePolicy(max_layers=invalid)

    def test_invalid_signal_calibration_and_stage_boundary_rejected(self):
        with self.assertRaisesRegex(ValueError, "prediction_uncertainty"):
            AdaptiveComputeSignals(
                task_complexity=0.1, prediction_uncertainty=float("nan"),
                prediction_stability=0.9, representation_convergence=0.9,
                evidence_sufficiency=0.9, answerability=0.9,
                budget_remaining_fraction=0.5,
            ).validate()
        with self.assertRaisesRegex(ValueError, "stage boundaries"):
            self.policy.decide(12, self.easy)
        malformed = AdaptiveComputeCalibration(
            model_fingerprint="not-a-digest", benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64, attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.9, 48: 1.0},
            max_quality_regression=0.01,
        )
        with self.assertRaisesRegex(ValueError, "model_fingerprint"):
            malformed.validate()


if __name__ == "__main__":
    unittest.main()
