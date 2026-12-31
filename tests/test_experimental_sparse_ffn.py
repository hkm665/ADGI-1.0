import unittest

try:
    import torch
    from torch.nn import functional as F
except ImportError:  # pragma: no cover
    torch = F = None

from adgi.experimental_sparse_ffn import block_sparse_swiglu_residual


@unittest.skipIf(torch is None, "PyTorch is required")
class BlockSparseSwiGLUResidualTests(unittest.TestCase):
    def _dense_reference(self, x, gate, up, down, blocks, block_size):
        mask = blocks.repeat_interleave(block_size, dim=-1).to(x.dtype)
        masked = x * mask
        hidden = F.silu(F.linear(masked, gate)) * F.linear(masked, up)
        delta = F.linear(hidden, down) * mask
        return x + delta

    def _fixture(self):
        torch.manual_seed(20261231)
        dtype = torch.float64
        x = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
        gate = torch.randn(12, 8, dtype=dtype, requires_grad=True)
        up = torch.randn(12, 8, dtype=dtype, requires_grad=True)
        down = torch.randn(8, 12, dtype=dtype, requires_grad=True)
        # Different positions use different capacities; one position is fully inactive.
        blocks = torch.tensor(
            [[[True, False, False, False],
              [True, True, False, False],
              [False, False, False, False]],
             [[False, True, False, True],
              [True, False, True, False],
              [True, True, True, True]]],
            dtype=torch.bool,
        )
        return x, gate, up, down, blocks

    def test_sparse_compact_path_matches_dense_masked_equation(self):
        x, gate, up, down, blocks = self._fixture()
        actual = block_sparse_swiglu_residual(
            x, gate, up, down, blocks, block_size=2
        )
        expected = self._dense_reference(x, gate, up, down, blocks, 2)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_forward_and_all_parameter_gradients_match_dense_reference(self):
        x, gate, up, down, blocks = self._fixture()
        coeff = torch.randn_like(x)
        actual = block_sparse_swiglu_residual(x, gate, up, down, blocks, block_size=2)
        actual_grads = torch.autograd.grad(
            (actual * coeff).sum(), (x, gate, up, down)
        )

        x2, gate2, up2, down2, blocks2 = self._fixture()
        expected = self._dense_reference(x2, gate2, up2, down2, blocks2, 2)
        expected_grads = torch.autograd.grad(
            (expected * coeff).sum(), (x2, gate2, up2, down2)
        )
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-9)

    def test_inactive_coordinates_keep_identity_residual_gradient(self):
        x, gate, up, down, blocks = self._fixture()
        coeff = torch.randn_like(x)
        output = block_sparse_swiglu_residual(x, gate, up, down, blocks, block_size=2)
        grad_x = torch.autograd.grad((output * coeff).sum(), x)[0]
        inactive = ~blocks.repeat_interleave(2, dim=-1)
        torch.testing.assert_close(grad_x[inactive], coeff[inactive], rtol=0, atol=0)

    def test_zero_active_capacity_is_exact_identity(self):
        x = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
        gate = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        up = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        down = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        blocks = torch.zeros(1, 2, 4, dtype=torch.bool)
        actual = block_sparse_swiglu_residual(x, gate, up, down, blocks, block_size=2)
        torch.testing.assert_close(actual, x, rtol=0, atol=0)
        grad_x = torch.autograd.grad(actual.sum(), x)[0]
        torch.testing.assert_close(grad_x, torch.ones_like(x), rtol=0, atol=0)

    def test_rejects_non_boolean_or_mismatched_masks(self):
        x, gate, up, down, blocks = self._fixture()
        with self.assertRaisesRegex(ValueError, "bool dtype"):
            block_sparse_swiglu_residual(x, gate, up, down, blocks.to(torch.int64), block_size=2)
        with self.assertRaisesRegex(ValueError, "shape"):
            block_sparse_swiglu_residual(x, gate, up, down, blocks[:, :, :-1], block_size=2)

    def test_rejects_non_divisible_width_and_invalid_block_size(self):
        x = torch.randn(1, 1, 7)
        gate = torch.randn(4, 7)
        up = torch.randn(4, 7)
        down = torch.randn(7, 4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            block_sparse_swiglu_residual(x, gate, up, down, torch.ones(1, 1, 3, dtype=torch.bool), block_size=2)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            block_sparse_swiglu_residual(x, gate, up, down, torch.ones(1, 1, 7, dtype=torch.bool), block_size=0)


if __name__ == "__main__":
    unittest.main()
