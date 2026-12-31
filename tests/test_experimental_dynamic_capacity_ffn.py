import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.experimental_dynamic_capacity_ffn import dense_st_swiglu_residual


@unittest.skipIf(torch is None, "PyTorch is required")
class DynamicCapacityFFNMechanicsTests(unittest.TestCase):
    def _fixture(self):
        torch.manual_seed(20261231)
        batch, sequence, width, hidden = 2, 5, 16, 24
        residual = torch.randn(batch, sequence, width, dtype=torch.float64, requires_grad=True)
        ffn_input = torch.randn(batch, sequence, width, dtype=torch.float64, requires_grad=True)
        gate = torch.randn(hidden, width, dtype=torch.float64, requires_grad=True) / 4
        up = torch.randn(hidden, width, dtype=torch.float64, requires_grad=True) / 4
        down = torch.randn(width, hidden, dtype=torch.float64, requires_grad=True) / 4
        logits = torch.randn(batch, sequence, 3, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[True] * 5, [True, True, True, False, False]])
        _, hard, st, _ = route_capacity_levels(logits, valid, representation_width=width)
        return residual, ffn_input, gate, up, down, logits, valid, hard, st

    def test_inactive_residual_coordinates_are_preserved_exactly(self):
        residual, ffn_input, gate, up, down, _, _, hard, st = self._fixture()
        output = dense_st_swiglu_residual(residual, ffn_input, gate, up, down, st)
        inactive = ~hard
        self.assertTrue(torch.equal(output[inactive], residual[inactive]))

    def test_gradients_reach_router_and_shared_ffn_basis(self):
        residual, ffn_input, gate, up, down, logits, valid, _, st = self._fixture()
        output = dense_st_swiglu_residual(residual, ffn_input, gate, up, down, st)
        probe = torch.randn_like(output)
        loss = (output * probe).sum()
        grads = torch.autograd.grad(loss, (logits, ffn_input, gate, up, down), allow_unused=True)
        for grad in grads:
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(float(grad.abs().sum().item()), 0.0)
        self.assertTrue(torch.equal(grads[0][~valid], torch.zeros_like(grads[0][~valid])))

    def test_all_inactive_mask_is_exact_residual_identity(self):
        residual = torch.randn(2, 3, 16, dtype=torch.float64)
        ffn_input = torch.randn_like(residual)
        gate = torch.randn(24, 16, dtype=torch.float64)
        up = torch.randn_like(gate)
        down = torch.randn(16, 24, dtype=torch.float64)
        mask = torch.zeros_like(residual)
        output = dense_st_swiglu_residual(residual, ffn_input, gate, up, down, mask)
        self.assertTrue(torch.equal(output, residual))

    def test_rejects_nonbinary_forward_mask_and_bad_projection_shape(self):
        residual = torch.randn(1, 2, 16)
        ffn_input = torch.randn_like(residual)
        gate = torch.randn(24, 16)
        up = torch.randn_like(gate)
        down = torch.randn(16, 24)
        with self.assertRaisesRegex(ValueError, "binary"):
            dense_st_swiglu_residual(residual, ffn_input, gate, up, down, torch.full_like(residual, 0.5))
        with self.assertRaisesRegex(ValueError, "down_weight"):
            dense_st_swiglu_residual(residual, ffn_input, gate, up, torch.randn(15, 24), torch.ones_like(residual))


if __name__ == "__main__":
    unittest.main()
