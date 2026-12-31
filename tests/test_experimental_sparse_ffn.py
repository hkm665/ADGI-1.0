import unittest

try:
    import torch
    from torch.nn import functional as F
except ImportError:  # pragma: no cover
    torch = F = None

from adgi.experimental_sparse_ffn import (
    block_sparse_swiglu_residual,
    block_sparse_swiglu_residual_grouped,
)


@unittest.skipIf(torch is None, "PyTorch is required")
class BlockSparseSwiGLUResidualTests(unittest.TestCase):
    def _dense_reference(self, residual, ffn_input, gate, up, down, blocks, block_size):
        mask = blocks.repeat_interleave(block_size, dim=-1).to(ffn_input.dtype)
        masked = ffn_input * mask
        hidden = F.silu(F.linear(masked, gate)) * F.linear(masked, up)
        delta = F.linear(hidden, down) * mask
        return residual + delta

    def _fixture(self):
        torch.manual_seed(20261231)
        dtype = torch.float64
        residual = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
        ffn_input = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
        gate = torch.randn(12, 8, dtype=dtype, requires_grad=True)
        up = torch.randn(12, 8, dtype=dtype, requires_grad=True)
        down = torch.randn(8, 12, dtype=dtype, requires_grad=True)
        blocks = torch.tensor(
            [[[True, False, False, False],
              [True, True, False, False],
              [False, False, False, False]],
             [[False, True, False, True],
              [True, False, True, False],
              [True, True, True, True]]],
            dtype=torch.bool,
        )
        return residual, ffn_input, gate, up, down, blocks

    def _run(self, values, blocks):
        residual, ffn_input, gate, up, down, _ = values
        return block_sparse_swiglu_residual(
            residual, ffn_input, gate, up, down, blocks, block_size=2
        )

    def test_sparse_compact_path_matches_dense_masked_equation(self):
        values = self._fixture()
        actual = self._run(values, values[-1])
        expected = self._dense_reference(*values[:-1], values[-1], 2)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_forward_and_all_parameter_gradients_match_dense_reference(self):
        values = self._fixture()
        coeff = torch.randn_like(values[0])
        actual = self._run(values, values[-1])
        actual_grads = torch.autograd.grad((actual * coeff).sum(), values[:-1])

        values2 = self._fixture()
        expected = self._dense_reference(*values2[:-1], values2[-1], 2)
        expected_grads = torch.autograd.grad((expected * coeff).sum(), values2[:-1])
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-9)

    def test_grouped_kernel_matches_per_position_reference_for_repeated_masks(self):
        values = self._fixture()
        repeated = values[-1].clone()
        repeated[0, 1] = repeated[0, 0]
        repeated[1, 1] = repeated[0, 0]
        residual, ffn_input, gate, up, down, _ = values
        actual = block_sparse_swiglu_residual_grouped(
            residual, ffn_input, gate, up, down, repeated, block_size=2
        )
        expected = block_sparse_swiglu_residual(
            residual, ffn_input, gate, up, down, repeated, block_size=2
        )
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_grouped_kernel_matches_reference_gradients_with_unique_masks(self):
        values = self._fixture()
        coeff = torch.randn_like(values[0])
        residual, ffn_input, gate, up, down, blocks = values
        actual = block_sparse_swiglu_residual_grouped(
            residual, ffn_input, gate, up, down, blocks, block_size=2
        )
        actual_grads = torch.autograd.grad((actual * coeff).sum(), values[:-1])

        values2 = self._fixture()
        residual2, input2, gate2, up2, down2, blocks2 = values2
        expected = block_sparse_swiglu_residual(
            residual2, input2, gate2, up2, down2, blocks2, block_size=2
        )
        expected_grads = torch.autograd.grad((expected * coeff).sum(), values2[:-1])
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-9)

    def test_independent_ffn_input_leaves_inactive_residual_with_identity_gradient(self):
        values = self._fixture()
        coeff = torch.randn_like(values[0])
        output = self._run(values, values[-1])
        grad_residual = torch.autograd.grad((output * coeff).sum(), values[0])[0]
        inactive = ~values[-1].repeat_interleave(2, dim=-1)
        torch.testing.assert_close(grad_residual[inactive], coeff[inactive], rtol=0, atol=0)

    def test_prenorm_can_couple_inactive_residual_into_active_ffn_gradient(self):
        torch.manual_seed(2027)
        residual = torch.randn(1, 1, 8, dtype=torch.float64, requires_grad=True)
        normalized = residual * torch.rsqrt(residual.square().mean(-1, keepdim=True) + 1e-5)
        gate = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
        up = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
        down = torch.randn(8, 6, dtype=torch.float64, requires_grad=True)
        blocks = torch.tensor([[[True, False, False, False]]])
        output = block_sparse_swiglu_residual(
            residual, normalized, gate, up, down, blocks, block_size=2
        )
        grad_residual = torch.autograd.grad(output.sum(), residual)[0]
        inactive = ~blocks.repeat_interleave(2, dim=-1)
        # RMSNorm's full-width scale couples inactive residual coordinates to
        # active normalized coordinates; the total gradient need not be one.
        self.assertTrue(torch.any((grad_residual[inactive] - 1.0).abs() > 1e-10).item())

    def test_inactive_ffn_input_coordinates_have_no_ffn_branch_gradient(self):
        values = self._fixture()
        output = self._run(values, values[-1])
        grad_input = torch.autograd.grad(output.sum(), values[1])[0]
        inactive = ~values[-1].repeat_interleave(2, dim=-1)
        torch.testing.assert_close(grad_input[inactive], torch.zeros_like(grad_input[inactive]), rtol=0, atol=0)

    def test_zero_active_capacity_is_exact_residual_identity(self):
        residual = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
        ffn_input = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
        gate = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        up = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        down = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        blocks = torch.zeros(1, 2, 4, dtype=torch.bool)
        actual = block_sparse_swiglu_residual(
            residual, ffn_input, gate, up, down, blocks, block_size=2
        )
        torch.testing.assert_close(actual, residual, rtol=0, atol=0)
        grad_residual = torch.autograd.grad(actual.sum(), residual)[0]
        torch.testing.assert_close(grad_residual, torch.ones_like(residual), rtol=0, atol=0)

    def test_inactive_coordinate_can_be_reactivated_by_a_later_layer(self):
        torch.manual_seed(91)
        residual = torch.randn(1, 1, 8, dtype=torch.float64)
        first_input = torch.randn_like(residual)
        second_input = torch.randn_like(residual)
        gate = torch.randn(6, 8, dtype=torch.float64)
        up = torch.randn(6, 8, dtype=torch.float64)
        down = torch.randn(8, 6, dtype=torch.float64)
        first_mask = torch.tensor([[[True, False, False, False]]])
        second_mask = torch.tensor([[[False, True, False, False]]])

        after_first = block_sparse_swiglu_residual(
            residual, first_input, gate, up, down, first_mask, block_size=2
        )
        inactive_idx = torch.tensor([2, 3])
        torch.testing.assert_close(
            after_first.index_select(-1, inactive_idx),
            residual.index_select(-1, inactive_idx),
            rtol=0, atol=0,
        )
        after_second = block_sparse_swiglu_residual(
            after_first, second_input, gate, up, down, second_mask, block_size=2
        )
        self.assertFalse(torch.equal(
            after_second.index_select(-1, inactive_idx),
            after_first.index_select(-1, inactive_idx),
        ))

    def test_rejects_non_boolean_or_mismatched_masks(self):
        values = self._fixture()
        with self.assertRaisesRegex(ValueError, "bool dtype"):
            self._run(values, values[-1].to(torch.int64))
        with self.assertRaisesRegex(ValueError, "shape"):
            self._run(values, values[-1][:, :, :-1])

    def test_rejects_non_divisible_width_and_invalid_block_size(self):
        residual = torch.randn(1, 1, 7)
        ffn_input = torch.randn_like(residual)
        gate, up, down = torch.randn(4, 7), torch.randn(4, 7), torch.randn(7, 4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            block_sparse_swiglu_residual(
                residual, ffn_input, gate, up, down,
                torch.ones(1, 1, 3, dtype=torch.bool), block_size=2
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            block_sparse_swiglu_residual(
                residual, ffn_input, gate, up, down,
                torch.ones(1, 1, 7, dtype=torch.bool), block_size=0
            )


if __name__ == "__main__":
    unittest.main()
