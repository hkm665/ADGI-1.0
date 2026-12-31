import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_sparse_norm import rms_norm_for_active_blocks


@unittest.skipIf(torch is None, "PyTorch is required")
class ActiveSubspaceRMSNormTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 2, 8, dtype=torch.float64, requires_grad=True)
        self.weight = torch.randn(8, dtype=torch.float64, requires_grad=True)
        self.blocks = torch.tensor(
            [[[True, False, False, False],
              [False, True, True, False]],
             [[True, True, True, True],
              [False, False, False, False]]],
            dtype=torch.bool,
        )

    def test_full_mode_matches_native_full_width_rmsnorm_equation(self):
        actual = rms_norm_for_active_blocks(
            self.x, self.blocks, self.weight, block_size=2, eps=1e-5, mode="full"
        )
        scale = torch.rsqrt(self.x.float().square().mean(-1, keepdim=True) + 1e-5)
        expected = self.x * scale.to(self.x.dtype) * self.weight
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_active_mode_matches_manual_active_subset_equation(self):
        actual = rms_norm_for_active_blocks(
            self.x, self.blocks, self.weight, block_size=2, eps=1e-5, mode="active"
        )
        mask = self.blocks.repeat_interleave(2, dim=-1)
        count = mask.sum(-1, keepdim=True).clamp_min(1).float()
        scale = torch.rsqrt(
            (self.x.float().square() * mask.float()).sum(-1, keepdim=True) / count + 1e-5
        )
        expected = self.x * scale.to(self.x.dtype) * self.weight * mask
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_active_mode_has_no_inactive_coordinate_gradient_path(self):
        x = self.x.detach().clone().requires_grad_(True)
        output = rms_norm_for_active_blocks(
            x, self.blocks, self.weight, block_size=2, mode="active"
        )
        grad = torch.autograd.grad(output.sum(), x)[0]
        inactive = ~self.blocks.repeat_interleave(2, dim=-1)
        torch.testing.assert_close(grad[inactive], torch.zeros_like(grad[inactive]), rtol=0, atol=0)

    def test_full_mode_retains_cross_coordinate_gradient_coupling(self):
        x = self.x.detach().clone().requires_grad_(True)
        output = rms_norm_for_active_blocks(
            x, self.blocks, self.weight, block_size=2, mode="full"
        )
        grad = torch.autograd.grad(output.sum(), x)[0]
        inactive = ~self.blocks.repeat_interleave(2, dim=-1)
        self.assertTrue(torch.any(grad[inactive].abs() > 1e-10).item())

    def test_full_and_active_modes_match_reference_gradients(self):
        mask = self.blocks.repeat_interleave(2, dim=-1)
        for mode in ("full", "active"):
            x_actual = self.x.detach().clone().requires_grad_(True)
            w_actual = self.weight.detach().clone().requires_grad_(True)
            actual = rms_norm_for_active_blocks(
                x_actual, self.blocks, w_actual, block_size=2, eps=1e-5, mode=mode
            )
            actual_loss = actual.square().sum()
            actual_grads = torch.autograd.grad(actual_loss, (x_actual, w_actual))

            x_ref = self.x.detach().clone().requires_grad_(True)
            w_ref = self.weight.detach().clone().requires_grad_(True)
            if mode == "full":
                scale = torch.rsqrt(x_ref.float().square().mean(-1, keepdim=True) + 1e-5)
                expected = x_ref * scale.to(x_ref.dtype) * w_ref
            else:
                count = mask.sum(-1, keepdim=True).clamp_min(1).float()
                mean_square = (x_ref.float().square() * mask.float()).sum(-1, keepdim=True) / count
                scale = torch.rsqrt(mean_square + 1e-5)
                expected = x_ref * scale.to(x_ref.dtype) * w_ref * mask
            ref_grads = torch.autograd.grad(expected.square().sum(), (x_ref, w_ref))
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            for actual_grad, ref_grad in zip(actual_grads, ref_grads):
                torch.testing.assert_close(actual_grad, ref_grad, rtol=1e-10, atol=1e-10)

    def test_rejects_integer_residual_and_nonfinite_epsilon(self):
        with self.assertRaisesRegex(TypeError, "floating-point"):
            rms_norm_for_active_blocks(
                self.x.detach().to(torch.int64), self.blocks, self.weight.detach(),
                block_size=2, mode="full"
            )
        with self.assertRaisesRegex(ValueError, "finite positive"):
            rms_norm_for_active_blocks(
                self.x, self.blocks, self.weight, block_size=2, eps=float("nan"), mode="full"
            )

    def test_zero_active_capacity_is_finite_zero(self):
        empty = torch.zeros_like(self.blocks)
        output = rms_norm_for_active_blocks(
            self.x, empty, self.weight, block_size=2, mode="active"
        )
        self.assertTrue(torch.isfinite(output).all().item())
        torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)

    def test_rejects_invalid_mode_and_mask_shape(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            rms_norm_for_active_blocks(
                self.x, self.blocks, self.weight, block_size=2, mode="unknown"
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            rms_norm_for_active_blocks(
                self.x, self.blocks[:, :, :-1], self.weight, block_size=2, mode="active"
            )


if __name__ == "__main__":
    unittest.main()
