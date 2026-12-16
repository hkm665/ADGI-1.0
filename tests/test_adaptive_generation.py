import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.adaptive_compute import AdaptiveComputePolicy
from adgi.adaptive_executor import TrustedRuntimeEvidence
from adgi.adaptive_generation import adaptive_generate
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class AdaptiveGenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        self.model = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=4, n_heads=4,
            n_kv_heads=2, d_ff=32, max_seq_len=8, dropout=0.0,
        )).eval()
        self.policy = AdaptiveComputePolicy(
            max_layers=4, stage_size=1, minimum_layers=2,
            allow_noncanonical_depth=True,
            max_task_complexity=1.0, max_prediction_uncertainty=1.0,
            min_prediction_stability=0.0, min_representation_convergence=0.0,
        )
        self.evidence = TrustedRuntimeEvidence(1.0, 1.0)

    def test_autoregressive_generation_appends_tokens(self):
        tokens = torch.tensor([[1, 4]])
        result = adaptive_generate(
            self.model, tokens, max_new_tokens=2,
            policy=self.policy, task_complexity=0.0,
            trusted_evidence=self.evidence,
            allow_early_exit=True,
        )
        self.assertEqual(result["sequences"].shape, (1, 4))
        self.assertEqual(result["generated_tokens"], 2)
        self.assertEqual(len(result["stage_traces"]), 2)

    def test_global_layer_budget_stops_without_overrun(self):
        tokens = torch.tensor([[1, 4]])
        result = adaptive_generate(
            self.model, tokens, max_new_tokens=3,
            policy=self.policy, task_complexity=0.0,
            trusted_evidence=self.evidence,
            max_total_layer_executions=2,
        )
        self.assertEqual(result["total_layer_executions"], 2)
        # Two layers are not a validated exit for this four-layer model.
        # The executor withholds partial logits, so generation must not sample.
        self.assertEqual(result["generated_tokens"], 0)
        self.assertEqual(result["sequences"].shape, (1, 2))
        self.assertTrue(result["incomplete"])
        self.assertEqual(result["stop_reason"], "adaptive_forward_incomplete")


if __name__ == "__main__":
    unittest.main()
