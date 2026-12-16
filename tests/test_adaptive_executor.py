"""Integration tests for adaptive staged execution and multi-exit training."""
import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.adaptive_compute import AdaptiveComputeCalibration, AdaptiveComputePolicy
from adgi.adaptive_controller import AdaptiveHaltingController
from adgi.adaptive_executor import compute_model_fingerprint
from adgi.adaptive_executor import (
    TrustedRuntimeEvidence,
    adaptive_forward,
    multi_exit_training_forward,
)
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class AdaptiveExecutorTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(71)
        cfg = NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
        )
        model = build_model(cfg).eval()
        # A deterministic confident exit head makes the calibration tests stable.
        model.lm_head = torch.nn.Linear(16, 32, bias=True)
        torch.nn.init.zeros_(model.lm_head.weight)
        torch.nn.init.constant_(model.lm_head.bias, -10.0)
        model.lm_head.bias.data[0] = 10.0
        return model

    def make_policy(self):
        return AdaptiveComputePolicy(
            max_layers=48, stage_size=8, minimum_layers=16,
            max_task_complexity=1.0, max_prediction_uncertainty=1.0,
            min_prediction_stability=0.0, min_representation_convergence=0.0,
            min_evidence_sufficiency=0.5, min_answerability=0.5,
        )

    def make_calibration(self, model):
        fingerprint = compute_model_fingerprint(model)
        return fingerprint, AdaptiveComputeCalibration(
            model_fingerprint=fingerprint,
            benchmark_sha256="b" * 64,
            validation_report_sha256="c" * 64,
            attestation_sha256="d" * 64,
            quality_lower_bounds={16: 0.999, 48: 1.0},
            max_quality_regression=0.01,
        )

    def evidence(self, **kw):
        values = dict(sufficiency=1.0, answerability=1.0)
        values.update(kw)
        return TrustedRuntimeEvidence(**values)

    def test_default_missing_evidence_falls_back_to_full_depth(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        result = adaptive_forward(model, tokens)
        self.assertEqual(result["executed_layers"], 48)
        self.assertFalse(result["early_exit"])
        self.assertTrue(result["requires_abstention_or_qualification"])

    def test_adaptive_forward_emits_finite_logits_and_audit(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        policy = self.make_policy()
        fingerprint, calibration = self.make_calibration(model)
        controller = AdaptiveHaltingController(hidden_dim=4).eval()
        for parameter in controller.parameters():
            torch.nn.init.zeros_(parameter)
        controller.network[-1].bias.data.fill_(10.0)
        result = adaptive_forward(
            model, tokens, policy=policy, task_complexity=0.0,
            trusted_evidence=self.evidence(),
            halting_controller=controller, halt_probability_threshold=0.9,
            calibration=calibration, model_fingerprint=fingerprint,
            allow_early_exit=True,
        )
        self.assertTrue(torch.isfinite(result["logits"]).all())
        self.assertEqual(result["executed_layers"], 16)
        self.assertTrue(result["early_exit"])
        self.assertEqual(len(result["audit"]), 2)

    def test_default_opt_in_executor_keeps_early_exit_disabled(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        policy = self.make_policy()
        result = adaptive_forward(
            model, tokens, policy=policy, task_complexity=0.0,
            trusted_evidence=self.evidence(),
        )
        self.assertEqual(result["executed_layers"], 48)
        self.assertFalse(result["early_exit"])

    def test_conflict_forces_full_depth(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        result = adaptive_forward(
            model, tokens, trusted_evidence=self.evidence(unresolved_conflict=True)
        )
        self.assertEqual(result["executed_layers"], 48)
        self.assertTrue(result["requires_abstention_or_qualification"])

    def test_zero_budget_returns_incomplete_without_executing_any_layer(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        result = adaptive_forward(
            model, tokens, trusted_evidence=self.evidence(),
            budget_remaining_fraction=0.0,
        )
        self.assertEqual(result["executed_layers"], 0)
        self.assertTrue(result["incomplete"])
        self.assertIsNone(result["logits"])

    def test_layer_budget_halts_at_boundary_and_marks_incomplete(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        result = adaptive_forward(
            model, tokens, trusted_evidence=self.evidence(),
            max_executed_layers=8,
        )
        self.assertEqual(result["base_executed_layers"], 8)
        self.assertEqual(result["executed_layers"], 8)
        self.assertTrue(result["incomplete"])
        self.assertIsNone(result["logits"])

    def test_full_depth_adaptive_logits_match_native_forward(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        native = model(tokens)["logits"]
        adaptive = adaptive_forward(
            model, tokens, trusted_evidence=self.evidence(out_of_distribution=True)
        )
        self.assertEqual(adaptive["executed_layers"], 48)
        self.assertTrue(torch.allclose(native, adaptive["logits"], atol=1e-6, rtol=1e-5))

    def test_context_prefix_and_lcsi_side_state_match_native_full_depth(self):
        torch.manual_seed(72)
        cfg = NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
            enable_lcsi=True,
        )
        model = build_model(cfg).eval()
        tokens = torch.tensor([[1, 4, 5]])
        context_ids = torch.tensor([[6, 7]])
        context_types = torch.tensor([[3, 4]])
        memory_vectors = torch.randn(1, 2, 16)
        memory_mask = torch.tensor([[1, 1]])
        native = model(
            tokens, context_input_ids=context_ids,
            context_type_ids=context_types,
            cognitive_state_vectors=memory_vectors,
            cognitive_state_mask=memory_mask,
        )["logits"]
        adaptive = adaptive_forward(
            model, tokens, context_input_ids=context_ids,
            context_type_ids=context_types,
            cognitive_state_vectors=memory_vectors,
            cognitive_state_mask=memory_mask,
            trusted_evidence=self.evidence(out_of_distribution=True),
        )
        self.assertTrue(torch.allclose(native, adaptive["logits"], atol=1e-6, rtol=1e-5))

    def test_bounded_recursive_refinement_respects_hard_pass_cap(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        result = adaptive_forward(
            model, tokens,
            trusted_evidence=self.evidence(unresolved_conflict=True),
            max_refinement_passes=2, refinement_layers=2,
        )
        self.assertEqual(result["base_executed_layers"], 48)
        self.assertEqual(result["executed_layers"], 52)
        self.assertEqual(result["refinement_passes"], 2)
        self.assertEqual(len(result["refinement_audit"]), 2)

    def test_multi_exit_training_backpropagates_through_all_stages(self):
        model = self.make_model()
        model.train()
        tokens = torch.tensor([[1, 4, 5, 6]])
        # A zeroed LM head blocks gradients into the Transformer; use a
        # non-degenerate head for the layer-participation assertion.
        with torch.no_grad():
            model.lm_head.weight.normal_(mean=0.0, std=0.02)
            model.lm_head.bias.zero_()
        output = multi_exit_training_forward(
            model, tokens, tokens, stage_size=8, distillation_coefficient=0.02
        )
        self.assertEqual(len(output["exits"]), 6)
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        for layer in model.layers:
            grad = layer.attention.q_proj.weight.grad
            self.assertIsNotNone(grad)
            self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_multi_exit_training_supports_context_and_lcsi(self):
        torch.manual_seed(73)
        cfg = NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=48, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
            enable_lcsi=True,
        )
        model = build_model(cfg).train()
        tokens = torch.tensor([[1, 4, 5, 6]])
        context_ids = torch.tensor([[7, 8]])
        context_types = torch.tensor([[3, 4]])
        memory_vectors = torch.randn(1, 2, 16)
        output = multi_exit_training_forward(
            model, tokens, tokens, stage_size=8,
            context_input_ids=context_ids,
            context_type_ids=context_types,
            cognitive_state_vectors=memory_vectors,
            distillation_coefficient=0.1,
        )
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        self.assertIsNotNone(model.layers[0].attention.q_proj.weight.grad)

    def test_exit_weights_must_match_stage_count(self):
        model = self.make_model()
        tokens = torch.tensor([[1, 4, 5]])
        with self.assertRaisesRegex(ValueError, "one value per stage"):
            multi_exit_training_forward(
                model, tokens, tokens, stage_size=8, exit_loss_weights=(1.0, 1.0)
            )


    def test_default_refinement_depth_adapts_to_small_models(self):
        tokens = torch.tensor([[1, 4, 5]])
        for layers in (1, 2, 4):
            with self.subTest(layers=layers):
                cfg = NativeTransformerConfig(
                    vocab_size=32, d_model=16, n_layers=layers, n_heads=4,
                    n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
                )
                model = build_model(cfg).eval()
                result = adaptive_forward(model, tokens, trusted_evidence=self.evidence())
                self.assertEqual(result["executed_layers"], layers)
                self.assertTrue(torch.isfinite(result["logits"]).all())

    def test_default_refinement_uses_bounded_model_depth(self):
        cfg = NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=4, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
        )
        model = build_model(cfg).eval()
        result = adaptive_forward(
            model, torch.tensor([[1, 4, 5]]),
            trusted_evidence=self.evidence(unresolved_conflict=True),
            max_refinement_passes=1,
        )
        self.assertEqual(result["base_executed_layers"], 4)
        self.assertEqual(result["refinement_passes"], 1)
        self.assertEqual(result["executed_layers"], 8)
        self.assertEqual(result["refinement_audit"][0]["reused_layer_start"], 0)

    def test_explicit_refinement_depth_above_model_depth_is_rejected(self):
        cfg = NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=4, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=16, dropout=0.0,
        )
        model = build_model(cfg).eval()
        with self.assertRaisesRegex(ValueError, "within model depth"):
            adaptive_forward(
                model, torch.tensor([[1, 4, 5]]),
                trusted_evidence=self.evidence(),
                max_refinement_passes=1,
                refinement_layers=5,
            )


if __name__ == "__main__":
    unittest.main()
