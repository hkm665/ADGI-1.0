"""Tests for the conservative adaptive-compute decision policy."""
import unittest

from adgi.adaptive_compute import (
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

    def test_minimum_depth_prevents_exit_at_eight_layers(self):
        decision = self.policy.decide(8, self.easy)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.next_layer_end, 16)

    def test_stable_low_complexity_task_can_exit_at_minimum_depth(self):
        decision = self.policy.decide(16, self.easy)
        self.assertEqual(decision.action, "halt_early")
        self.assertIsNone(decision.next_layer_end)
        self.assertFalse(decision.requires_abstention_or_qualification)

    def test_unstable_prediction_continues_to_next_stage(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "prediction_stability": 0.50}
        )
        decision = self.policy.decide(16, signals)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.next_layer_end, 24)

    def test_conflict_forces_full_depth_and_qualification(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "unresolved_conflict": True}
        )
        decision = self.policy.decide(16, signals)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.required_minimum_depth, 48)
        self.assertTrue(decision.requires_abstention_or_qualification)

    def test_insufficient_evidence_forces_full_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "evidence_sufficiency": 0.20}
        )
        decision = self.policy.decide(24, signals)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.required_minimum_depth, 48)

    def test_out_of_distribution_forces_full_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "out_of_distribution": True}
        )
        decision = self.policy.decide(32, signals)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.required_minimum_depth, 48)

    def test_low_source_reliability_forces_full_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "source_reliability": 0.1}
        )
        decision = self.policy.decide(24, signals)
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.required_minimum_depth, 48)

    def test_high_stakes_precision_forces_full_depth(self):
        signals = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "high_stakes_precision": True}
        )
        decision = self.policy.decide(24, signals)
        self.assertEqual(decision.action, "continue")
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

    def test_invalid_signal_and_non_boundary_rejected(self):
        with self.assertRaisesRegex(ValueError, "prediction_uncertainty"):
            AdaptiveComputeSignals(
                task_complexity=0.1,
                prediction_uncertainty=float("nan"),
                prediction_stability=0.9,
                representation_convergence=0.9,
                evidence_sufficiency=0.9,
                answerability=0.9,
                budget_remaining_fraction=0.5,
            ).validate()
        with self.assertRaisesRegex(ValueError, "stage boundaries"):
            self.policy.decide(12, self.easy)


if __import__("importlib").util.find_spec("torch") is None:
    pass


if __name__ == "__main__":
    unittest.main()
