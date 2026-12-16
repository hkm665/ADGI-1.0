import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.adaptive_controller import (
    AdaptiveHaltingController,
    FEATURE_ORDER,
    halting_controller_objective,
    load_adaptive_halting_controller,
)
from adgi.adaptive_compute import AdaptiveComputeCalibration, AdaptiveComputePolicy
from adgi.adaptive_executor import TrustedRuntimeEvidence, adaptive_forward, compute_model_fingerprint
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class AdaptiveControllerTests(unittest.TestCase):
    def test_controller_objective_backpropagates(self):
        controller = AdaptiveHaltingController(hidden_dim=8)
        features = torch.rand(5, 11)
        targets = torch.tensor([0, 1, 0, 1, 1], dtype=torch.float32)
        result = halting_controller_objective(
            controller, features, targets, ponder_coefficient=0.02
        )
        self.assertTrue(torch.isfinite(result["loss"]))
        result["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in controller.parameters()))

    def test_controller_checkpoint_loads_with_weights_only_unpickler(self):
        controller = AdaptiveHaltingController(hidden_dim=4)
        payload = {
            "schema_version": 1,
            "feature_count": len(FEATURE_ORDER),
            "feature_order": list(FEATURE_ORDER),
            "model_config": {"hidden_dim": 4},
            "model_state_dict": controller.state_dict(),
            "calibration": {"threshold": 0.95, "satisfied": True},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controller.pt"
            torch.save(payload, path)
            loaded, calibration = load_adaptive_halting_controller(path)
        self.assertFalse(loaded.training)
        self.assertEqual(calibration["threshold"], 0.95)

    def test_model_fingerprint_is_deterministic_and_weight_sensitive(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
            enable_lcsi=True,
        )).eval()
        first = compute_model_fingerprint(model)
        self.assertEqual(first, compute_model_fingerprint(model))
        with torch.no_grad():
            model.layers[0].attention.q_proj.weight[0, 0].add_(0.01)
        self.assertNotEqual(first, compute_model_fingerprint(model))

    def test_controller_without_quality_calibration_cannot_early_exit(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
        )).eval()
        model.lm_head = torch.nn.Linear(16, 32, bias=True)
        torch.nn.init.zeros_(model.lm_head.weight)
        torch.nn.init.constant_(model.lm_head.bias, -10.0)
        model.lm_head.bias.data[0] = 10.0
        controller = AdaptiveHaltingController(hidden_dim=4).eval()
        for parameter in controller.parameters():
            torch.nn.init.zeros_(parameter)
        controller.network[-1].bias.data.fill_(10.0)
        policy = AdaptiveComputePolicy(
            max_layers=48, stage_size=8, minimum_layers=16,
            max_task_complexity=1.0, max_prediction_uncertainty=1.0,
            min_prediction_stability=0.0, min_representation_convergence=0.0,
        )
        result = adaptive_forward(
            model, torch.tensor([[1, 4, 5]]), policy=policy,
            task_complexity=0.0,
            trusted_evidence=TrustedRuntimeEvidence(1.0, 1.0),
            halting_controller=controller, allow_early_exit=True,
        )
        self.assertEqual(result["executed_layers"], 48)
        self.assertFalse(result["early_exit"])

    def test_controller_below_threshold_blocks_policy_early_exit(self):
        torch.manual_seed(9)
        model = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
        )).eval()
        model.lm_head = torch.nn.Linear(16, 32, bias=True)
        torch.nn.init.zeros_(model.lm_head.weight)
        torch.nn.init.constant_(model.lm_head.bias, -10.0)
        model.lm_head.bias.data[0] = 10.0
        fingerprint = compute_model_fingerprint(model)
        calibration = AdaptiveComputeCalibration(
            model_fingerprint=fingerprint,
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.999, 48: 1.0},
            max_quality_regression=0.01,
        )
        policy = AdaptiveComputePolicy(
            max_layers=48, stage_size=8, minimum_layers=16,
            max_task_complexity=1.0, max_prediction_uncertainty=1.0,
            min_prediction_stability=0.0, min_representation_convergence=0.0,
        )
        controller = AdaptiveHaltingController(hidden_dim=4).eval()
        for parameter in controller.parameters():
            torch.nn.init.zeros_(parameter)
        controller.network[-1].bias.data.fill_(-10.0)
        result = adaptive_forward(
            model, torch.tensor([[1, 4, 5]]), policy=policy,
            task_complexity=0.0,
            trusted_evidence=TrustedRuntimeEvidence(1.0, 1.0),
            halting_controller=controller, halt_probability_threshold=0.9,
            calibration=calibration, model_fingerprint=fingerprint,
            allow_early_exit=True,
        )
        self.assertEqual(result["executed_layers"], 48)
        self.assertIsNotNone(result["audit"][1].halting_probability)
        self.assertLess(result["audit"][1].halting_probability, 0.9)

    def test_controller_above_threshold_allows_policy_approved_exit(self):
        torch.manual_seed(10)
        model = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
        )).eval()
        model.lm_head = torch.nn.Linear(16, 32, bias=True)
        torch.nn.init.zeros_(model.lm_head.weight)
        torch.nn.init.constant_(model.lm_head.bias, -10.0)
        model.lm_head.bias.data[0] = 10.0
        fingerprint = compute_model_fingerprint(model)
        calibration = AdaptiveComputeCalibration(
            model_fingerprint=fingerprint,
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.999, 48: 1.0},
            max_quality_regression=0.01,
        )
        policy = AdaptiveComputePolicy(
            max_layers=48, stage_size=8, minimum_layers=16,
            max_task_complexity=1.0, max_prediction_uncertainty=1.0,
            min_prediction_stability=0.0, min_representation_convergence=0.0,
        )
        controller = AdaptiveHaltingController(hidden_dim=4).eval()
        for parameter in controller.parameters():
            torch.nn.init.zeros_(parameter)
        controller.network[-1].bias.data.fill_(10.0)
        result = adaptive_forward(
            model, torch.tensor([[1, 4, 5]]), policy=policy,
            task_complexity=0.0,
            trusted_evidence=TrustedRuntimeEvidence(1.0, 1.0),
            halting_controller=controller, halt_probability_threshold=0.9,
            calibration=calibration, model_fingerprint=fingerprint,
            allow_early_exit=True,
        )
        self.assertEqual(result["executed_layers"], 16)
        self.assertTrue(result["early_exit"])


if __name__ == "__main__":
    unittest.main()
