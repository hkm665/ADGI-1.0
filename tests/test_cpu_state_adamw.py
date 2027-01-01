import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.cpu_state_adamw import CPUStateAdamW


@unittest.skipIf(torch is None, "PyTorch is required")
class CPUStateAdamWTests(unittest.TestCase):
    def test_matches_torch_adamw_across_multiple_steps(self):
        torch.manual_seed(2718)
        initial = torch.randn(7, dtype=torch.float64)
        expected = torch.nn.Parameter(initial.clone())
        actual = torch.nn.Parameter(initial.clone())
        reference = torch.optim.AdamW(
            [expected], lr=2e-3, betas=(0.8, 0.95), eps=1e-9, weight_decay=0.03
        )
        offloaded = CPUStateAdamW(
            [actual], lr=2e-3, betas=(0.8, 0.95), eps=1e-9, weight_decay=0.03
        )

        for step in range(5):
            grad = torch.linspace(-0.4, 0.7, 7, dtype=torch.float64) * (step + 1)
            expected.grad = grad.clone()
            actual.grad = grad.clone()
            reference.step()
            offloaded.step()
            reference.zero_grad(set_to_none=True)
            offloaded.zero_grad(set_to_none=True)
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)

        state = offloaded.state[actual]
        self.assertEqual(state["exp_avg"].device.type, "cpu")
        self.assertEqual(state["exp_avg_sq"].device.type, "cpu")
        self.assertEqual(state["step"], 5)

    def test_no_gradient_does_not_initialize_state(self):
        parameter = torch.nn.Parameter(torch.ones(3))
        optimizer = CPUStateAdamW([parameter])
        optimizer.step()
        self.assertEqual(len(optimizer.state), 0)

    def test_sparse_gradient_is_rejected(self):
        parameter = torch.nn.Parameter(torch.ones(3))
        optimizer = CPUStateAdamW([parameter])
        parameter.grad = torch.sparse_coo_tensor(
            torch.tensor([[0]]), torch.tensor([1.0]), size=(3,)
        )
        with self.assertRaisesRegex(RuntimeError, "sparse gradients"):
            optimizer.step()


if __name__ == "__main__":
    unittest.main()
