import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

from adgi.chunked_dynamic_capacity_ffn import chunked_dynamic_capacity_swiglu_residual


@unittest.skipIf(torch is None, "PyTorch is required")
class ChunkedDynamicCapacityFFNTests(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(31415)
        dtype = torch.float64
        batch, width, hidden = 4, 8, 11
        residual = torch.randn(batch, width, dtype=dtype, requires_grad=True)
        x = torch.randn(batch, width, dtype=dtype, requires_grad=True)
        wg = torch.randn(hidden, width, dtype=dtype, requires_grad=True)
        wu = torch.randn(hidden, width, dtype=dtype, requires_grad=True)
        wd = torch.randn(width, hidden, dtype=dtype, requires_grad=True)
        hard = torch.tensor([
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=torch.bool)
        st = hard.to(dtype).requires_grad_()
        return residual, x, wg, wu, wd, hard, st

    @staticmethod
    def _dense(args):
        residual, x, wg, wu, wd, hard, st = args
        masked_x = x * st
        gate = F.linear(masked_x, wg)
        up = F.linear(masked_x, wu)
        delta = F.linear(F.silu(gate) * up, wd)
        return residual + st * delta

    def _compare_all_gradients(self, use_checkpoint):
        # _inputs resets the seed, so both graphs receive identical values.
        dense_args = self._inputs()
        chunk_args = self._inputs()
        dense_out = self._dense(dense_args)
        chunk_out = chunked_dynamic_capacity_swiglu_residual(
            *chunk_args,
            input_chunk_size=3,
            output_chunk_size=3,
            use_checkpoint=use_checkpoint,
        )
        torch.testing.assert_close(chunk_out, dense_out, rtol=1e-10, atol=1e-10)
        coeff = torch.linspace(0.2, 1.3, dense_out.numel(), dtype=dense_out.dtype).reshape_as(dense_out)
        (dense_out * coeff).sum().backward()
        (chunk_out * coeff).sum().backward()
        # Inactive coordinates must retain straight-through gradients; otherwise
        # the representation router cannot learn to grow capacity.
        self.assertTrue(torch.any(chunk_args[-1].grad[0, 2:] != 0))
        names = ("residual", "ffn_input", "gate_weight", "up_weight", "down_weight", "hard_mask", "st_mask")
        for name, dense_value, chunk_value in zip(names, dense_args, chunk_args):
            if dense_value.is_floating_point() and dense_value.requires_grad:
                with self.subTest(gradient=name):
                    torch.testing.assert_close(
                        chunk_value.grad, dense_value.grad, rtol=1e-9, atol=1e-9
                    )

    def test_chunked_forward_and_all_gradients_match_dense(self):
        self._compare_all_gradients(use_checkpoint=False)

    def test_checkpointed_chunked_forward_and_all_gradients_match_dense(self):
        self._compare_all_gradients(use_checkpoint=True)

    def test_rejects_invalid_chunk_sizes(self):
        args = self._inputs()
        with self.assertRaisesRegex(ValueError, "input_chunk_size"):
            chunked_dynamic_capacity_swiglu_residual(
                *args, input_chunk_size=0
            )


if __name__ == "__main__":
    unittest.main()
