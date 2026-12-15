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
        self.assertTrue(torch.equal(stats["expert_token_counts"], stats["expert_assignment_counts"]))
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
        self.assertEqual(int(result["router_stats"]["active_expert_count"]), 0)
        self.assertEqual(float(result["router_stats"]["load_concentration"]), 0.0)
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

    def test_top1_and_top2_router_gradients_are_finite_and_nonzero(self):
        for top_k in (1, 2):
            torch.manual_seed(101 + top_k)
            layer = NativeTopKMoE(16, 32, num_experts=4, top_k=top_k)
            hidden = torch.ones(2, 4, 16, requires_grad=True)
            with torch.no_grad():
                layer.router.weight.zero_()
                layer.router.weight[0].fill_(0.1)
            result = layer(hidden)
            task_loss = result["hidden_states"].square().mean()
            task_loss.backward(retain_graph=True)
            task_gradient = layer.router.weight.grad.detach().clone()
            self.assertTrue(torch.isfinite(task_gradient).all().item())
            self.assertGreater(float(task_gradient.abs().sum()), 0.0)

            layer.zero_grad(set_to_none=True)
            result["aux_loss"].backward()
            balance_gradient = layer.router.weight.grad
            self.assertIsNotNone(balance_gradient)
            self.assertTrue(torch.isfinite(balance_gradient).all().item())
            self.assertGreater(float(balance_gradient.abs().sum()), 0.0)

    def test_extreme_router_collapse_and_uniform_tie_telemetry(self):
        layer = NativeTopKMoE(16, 32, num_experts=4, top_k=1)
        hidden = torch.ones(1, 5, 16)
        with torch.no_grad():
            layer.router.weight.zero_()
        uniform = layer(hidden)
        stats = uniform["router_stats"]
        self.assertEqual(stats["routed_token_count"], 5)
        self.assertEqual(int(stats["expert_assignment_counts"].sum()), 5)
        self.assertEqual(int((stats["expert_assignment_counts"] > 0).sum()), 1)
        self.assertTrue(torch.allclose(
            stats["expert_importance"],
            torch.full((4,), 0.25),
            atol=1e-6,
        ))
        self.assertTrue(torch.isfinite(uniform["aux_loss"]).item())
        self.assertEqual(int(stats["active_expert_count"]), 1)
        self.assertAlmostEqual(float(stats["load_concentration"]), 4.0, places=5)
        with torch.no_grad():
            layer.router.weight[0].fill_(1.0)
        collapsed = layer(hidden)
        collapsed_stats = collapsed["router_stats"]
        self.assertEqual(int(collapsed_stats["expert_assignment_counts"][0]), 5)
        self.assertGreater(float(collapsed_stats["expert_importance"][0]), 0.9)
        self.assertEqual(int(collapsed_stats["active_expert_count"]), 1)
        self.assertAlmostEqual(float(collapsed_stats["load_concentration"]), 4.0, places=5)
        self.assertTrue(torch.isfinite(collapsed["aux_loss"]).item())

    def test_single_token_and_non_contiguous_input(self):
        layer = self.make_layer()
        single = layer(torch.randn(1, 1, 16))
        self.assertEqual(single["router_stats"]["routed_token_count"], 1)
        self.assertEqual(int(single["router_stats"]["expert_assignment_counts"].sum()), 2)
        non_contiguous = torch.randn(2, 16, 5).transpose(1, 2)
        self.assertFalse(non_contiguous.is_contiguous())
        result = layer(non_contiguous)
        self.assertEqual(tuple(result["hidden_states"].shape), (2, 5, 16))
        self.assertTrue(torch.isfinite(result["hidden_states"]).all().item())

    def test_cpu_bfloat16_autocast_accumulates_safely(self):
        layer = self.make_layer()
        hidden = torch.randn(1, 3, 16)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            result = layer(hidden)
            loss = result["hidden_states"].float().square().mean() + result["aux_loss"]
        self.assertTrue(torch.isfinite(result["hidden_states"]).all().item())
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(layer.router.weight.grad)
        self.assertTrue(torch.isfinite(layer.router.weight.grad).all().item())

    def test_non_finite_router_and_expert_outputs_fail_closed(self):
        router_model = self.make_layer()
        with torch.no_grad():
            router_model.router.weight[0, 0] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "router produced non-finite logits"):
            router_model(torch.randn(1, 2, 16))

        expert_model = self.make_layer()
        with torch.no_grad():
            expert_model.experts[0].gate_proj.weight.fill_(float("nan"))
            expert_model.router.weight.zero_()
            expert_model.router.bias if expert_model.router.bias is not None else None
        # Force every valid token through expert zero.
        with torch.no_grad():
            expert_model.router.weight[0].fill_(10.0)
        with self.assertRaisesRegex(FloatingPointError, "expert .* non-finite outputs"):
            expert_model(torch.randn(1, 2, 16))

    def test_hidden_states_with_unsupported_parameter_dtype_fail_early(self):
        layer = self.make_layer()
        with self.assertRaisesRegex(ValueError, "dtype must match"):
            layer(torch.randn(1, 2, 16, dtype=torch.float64))

    def test_hidden_states_on_wrong_device_fail_before_linear(self):
        layer = self.make_layer()
        if hasattr(torch, "device"):
            meta_hidden = torch.empty((1, 2, 16), device="meta")
            with self.assertRaisesRegex(ValueError, "parameter device"):
                layer(meta_hidden)

    def test_auxiliary_coefficient_validation(self):
        for value in (float("nan"), float("inf"), -0.1, True):
            with self.assertRaises(ValueError):
                NativeTopKMoE(16, 32, aux_loss_coefficient=value)

if __name__ == "__main__":
    unittest.main()
