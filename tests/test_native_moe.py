import unittest
try:
    import torch
except ImportError:
    torch = None
from adgi.native_moe import NativeTopKMoE

@unittest.skipIf(torch is None, "PyTorch is required")
class NativeTopKMoETests(unittest.TestCase):
    def make_layer(self, **kwargs):
        return NativeTopKMoE(16, 32, num_experts=4, top_k=2, **kwargs)

    def test_shape_and_topk_assignment_accounting(self):
        result = self.make_layer()(torch.randn(2, 5, 16))
        self.assertEqual(tuple(result["hidden_states"].shape), (2, 5, 16))
        stats = result["router_stats"]
        self.assertEqual(stats["routed_token_count"], 10)
        self.assertEqual(int(stats["expert_token_counts"].sum()), 20)
        self.assertAlmostEqual(float(stats["expert_token_fraction"].sum()), 1.0, places=6)
        self.assertTrue(torch.isfinite(result["aux_loss"]).item())

    def test_padding_is_excluded_and_zeroed(self):
        x = torch.randn(1, 4, 16)
        mask = torch.tensor([[1, 0, 1, 0]])
        result = self.make_layer()(x, attention_mask=mask)
        self.assertEqual(result["router_stats"]["routed_token_count"], 2)
        self.assertEqual(int(result["router_stats"]["expert_token_counts"].sum()), 4)
        self.assertTrue(torch.equal(result["hidden_states"][:, 1::2], torch.zeros(1, 2, 16)))

    def test_empty_mask_returns_differentiable_zero(self):
        x = torch.randn(2, 3, 16, requires_grad=True)
        result = self.make_layer()(x, attention_mask=torch.zeros(2, 3, dtype=torch.long))
        self.assertTrue(torch.equal(result["hidden_states"], torch.zeros_like(x)))
        self.assertEqual(result["router_stats"]["routed_token_count"], 0)
        self.assertEqual(float(result["aux_loss"]), 0.0)
        result["aux_loss"].backward()
        self.assertIsNotNone(x.grad)

    def test_task_and_balance_loss_backpropagate(self):
        torch.manual_seed(41)
        layer = self.make_layer()
        x = torch.randn(2, 4, 16, requires_grad=True)
        result = layer(x)
        (result["hidden_states"].pow(2).mean() + result["aux_loss"]).backward()
        self.assertIsNotNone(layer.router.weight.grad)
        self.assertGreater(float(layer.router.weight.grad.abs().sum()), 0.0)
        self.assertTrue(any(
            expert.down_proj.weight.grad is not None
            and float(expert.down_proj.weight.grad.abs().sum()) > 0
            for expert in layer.experts
        ))

    def test_top1_and_topk_bounds(self):
        layer = NativeTopKMoE(16, 32, num_experts=3, top_k=1)
        result = layer(torch.randn(1, 3, 16))
        self.assertEqual(int(result["router_stats"]["expert_token_counts"].sum()), 3)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            NativeTopKMoE(16, 32, num_experts=2, top_k=3)

    def test_rejects_bad_masks_and_dispatch_overflow(self):
        layer = NativeTopKMoE(16, 32, num_experts=4, top_k=2, max_routed_tokens=2)
        x = torch.randn(1, 3, 16)
        with self.assertRaisesRegex(ValueError, "zero/one"):
            layer(x, attention_mask=torch.tensor([[1, 2, 1]]))
        with self.assertRaisesRegex(ValueError, "max_routed_tokens"):
            layer(x)

    def test_non_finite_hidden_states_are_rejected_before_routing(self):
        layer = self.make_layer()
        for value in (float("nan"), float("inf"), float("-inf")):
            x = torch.zeros(1, 2, 16)
            x[0, 0, 0] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite values"):
                    layer(x)

    def test_auxiliary_coefficient_validation(self):
        for value in (float("nan"), float("inf"), -0.1, True):
            with self.assertRaises(ValueError):
                NativeTopKMoE(16, 32, aux_loss_coefficient=value)

if __name__ == "__main__":
    unittest.main()
