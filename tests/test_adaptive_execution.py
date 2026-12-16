import unittest

import torch
from torch import nn

from adgi.adaptive_compute import (
    AdaptiveComputeCalibration,
    AdaptiveComputeSignals,
)
from adgi.adaptive_execution import AdaptiveExecutionRunner
from adgi.native_transformer import NativeTransformerConfig, build_model


class ConstantController(nn.Module):
    def __init__(self, logit):
        super().__init__()
        self.logit = float(logit)

    def forward(self, features):
        return torch.full(
            (features.shape[0],), self.logit,
            dtype=features.dtype, device=features.device,
        )


class AdaptiveExecutionRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=16, n_layers=48, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=64,
            max_position_embeddings=64, dropout=0.0,
        )).eval()
        self.input_ids = torch.tensor([[1, 5, 8, 13, 21, 34, 3]], dtype=torch.long)
        self.fingerprint = "f" * 64
        self.calibration = AdaptiveComputeCalibration(
            model_fingerprint=self.fingerprint,
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.995, 24: 0.997, 32: 0.998, 40: 0.999, 48: 1.0},
            max_quality_regression=0.01,
        )
        self.easy = AdaptiveComputeSignals(
            task_complexity=0.10,
            prediction_uncertainty=0.05,
            prediction_stability=0.98,
            representation_convergence=0.97,
            evidence_sufficiency=0.95,
            answerability=0.99,
            budget_remaining_fraction=0.80,
            source_reliability=0.95,
        )

    def test_missing_calibration_runs_all_48_real_layers_and_matches_reference(self):
        expected = self.model(self.input_ids)["logits"]
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: self.easy,
            controller=ConstantController(20.0),
            controller_threshold=0.9,
            calibration=None,
            model_fingerprint=self.fingerprint,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertEqual(result["action"], "halt_max_depth")
        self.assertTrue(result["answer_eligible"])
        torch.testing.assert_close(result["logits"], expected, rtol=1e-5, atol=1e-6)

    def test_matched_calibration_and_trained_controller_execute_only_16_layers(self):
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: self.easy,
            controller=ConstantController(20.0),
            controller_threshold=0.9,
            calibration=self.calibration,
            model_fingerprint=self.fingerprint,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 16)
        self.assertEqual(result["exit_layer"], 16)
        self.assertEqual(result["action"], "halt_early")
        self.assertTrue(result["answer_eligible"])
        self.assertGreater(result["controller_halt_probability"], 0.99)

    def test_low_controller_probability_forces_full_depth(self):
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: self.easy,
            controller=ConstantController(-20.0),
            controller_threshold=0.9,
            calibration=self.calibration,
            model_fingerprint=self.fingerprint,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertEqual(result["action"], "halt_max_depth")
        self.assertIn(
            "trained_controller_threshold_not_met",
            [item["reason"] for item in result["decisions"]],
        )

    def test_model_fingerprint_mismatch_disables_early_exit(self):
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: self.easy,
            controller=ConstantController(20.0),
            controller_threshold=0.9,
            calibration=self.calibration,
            model_fingerprint="e" * 64,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertEqual(result["fallback_reason"], "model_fingerprint_mismatch")

    def test_high_risk_signals_force_full_depth_and_qualification(self):
        risky = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "out_of_distribution": True}
        )
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: risky,
            controller=ConstantController(20.0),
            controller_threshold=0.9,
            calibration=self.calibration,
            model_fingerprint=self.fingerprint,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertTrue(result["requires_abstention_or_qualification"])
        self.assertFalse(result["answer_eligible"])

    def test_budget_exhaustion_returns_no_answer_and_marks_incomplete(self):
        exhausted = AdaptiveComputeSignals(
            **{**self.easy.__dict__, "budget_remaining_fraction": 0.0}
        )
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: exhausted,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 8)
        self.assertEqual(result["action"], "halt_budget")
        self.assertIsNone(result["logits"])
        self.assertFalse(result["answer_eligible"])

    def test_missing_signal_provider_uses_full_depth_without_false_abstention(self):
        result = AdaptiveExecutionRunner()(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertEqual(result["fallback_reason"], "runtime_signal_provider_missing")
        self.assertTrue(result["answer_eligible"])

    def test_signal_provider_failure_fails_closed_to_full_depth_and_qualification(self):
        def broken_provider(hidden, layer):
            raise RuntimeError("signal unavailable")

        runner = AdaptiveExecutionRunner(signals_provider=broken_provider)
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertFalse(result["answer_eligible"])
        self.assertIn("runtime_signal_provider_failure", result["fallback_reason"])

    def test_invalid_calibration_falls_back_to_full_depth(self):
        invalid = AdaptiveComputeCalibration(
            model_fingerprint="not-a-digest",
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.99, 48: 1.0},
            max_quality_regression=0.01,
        )
        runner = AdaptiveExecutionRunner(
            signals_provider=lambda hidden, layer: self.easy,
            controller=ConstantController(20.0),
            controller_threshold=0.9,
            calibration=invalid,
            model_fingerprint=self.fingerprint,
        )
        result = runner(self.model, self.input_ids)
        self.assertEqual(result["executed_layers"], 48)
        self.assertEqual(result["fallback_reason"], "invalid_quality_calibration")

    def test_training_mode_is_rejected(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError, "inference-only"):
            AdaptiveExecutionRunner()(self.model, self.input_ids)


if __name__ == "__main__":
    unittest.main()
