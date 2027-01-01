import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.cpu_paged_dynamic_capacity_ffn import cpu_paged_dynamic_capacity_swiglu_residual


@unittest.skipIf(torch is None, "PyTorch is required")
class CPUPagedDynamicCapacityFFNTests(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(99173)
        dtype = torch.float64
        batch, width, hidden = 4, 8, 13
        residual = torch.randn(batch, width, dtype=dtype, requires_grad=True)
        x = torch.randn(batch, width, dtype=dtype, requires_grad=True)
        wg = torch.randn(hidden, width, dtype=dtype, requires_grad=True)
        wu = torch.randn(hidden, width, dtype=dtype, requires_grad=True)
        wd = torch.randn(width, hidden, dtype=dtype, requires_grad=True)
        logits = torch.randn(batch, 1, 3, dtype=dtype, requires_grad=True)
        valid = torch.ones(batch, 1, dtype=torch.bool)
        _, hard3, st3, probs3 = route_capacity_levels(logits, valid, representation_width=width)
        return residual, x, wg, wu, wd, logits, hard3[:, 0, :], st3[:, 0, :], probs3[:, 0, :]

    @staticmethod
    def _dense(args):
        residual, x, wg, wu, wd, logits, hard, st, probs = args
        gate = F.linear(x * st, wg)
        up = F.linear(x * st, wu)
        delta = F.linear(F.silu(gate) * up, wd)
        return residual + st * delta

    def test_cpu_master_paged_forward_and_all_gradients_match_dense(self):
        for chunk_size in (1, 3, 7, 32):
            sparse_args = self._inputs()
            dense_args = self._inputs()
            sparse = cpu_paged_dynamic_capacity_swiglu_residual(
                sparse_args[0], sparse_args[1], sparse_args[2], sparse_args[3],
                sparse_args[4], sparse_args[6], sparse_args[8],
                hidden_chunk_size=chunk_size,
            )
            dense = self._dense(dense_args)
            torch.testing.assert_close(sparse, dense, rtol=1e-10, atol=1e-10)
            coeff = torch.linspace(0.15, 1.2, dense.numel(), dtype=dense.dtype).reshape_as(dense)
            (sparse * coeff).sum().backward()
            (dense * coeff).sum().backward()
            names = ("residual", "input", "gate", "up", "down", "router_logits")
            for name, actual, expected in zip(names, sparse_args[:6], dense_args[:6]):
                with self.subTest(chunk_size=chunk_size, gradient=name):
                    torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-9, atol=1e-9)
            for name, actual, expected in zip(("gate_cpu", "up_cpu", "down_cpu"), sparse_args[2:5], dense_args[2:5]):
                with self.subTest(chunk_size=chunk_size, gradient=name):
                    self.assertEqual(actual.grad.device.type, "cpu")
                    torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-9, atol=1e-9)

    def test_cpu_master_weights_remain_cpu_through_adamw_step(self):
        args = self._inputs()
        output = cpu_paged_dynamic_capacity_swiglu_residual(
            args[0], args[1], args[2], args[3], args[4], args[6], args[8],
            hidden_chunk_size=3,
        )
        output.square().mean().backward()
        optimizer = torch.optim.AdamW((args[2], args[3], args[4]), lr=1e-3)
        optimizer.step()
        for parameter in args[2:5]:
            self.assertEqual(parameter.device.type, "cpu")
            self.assertEqual(optimizer.state[parameter]["exp_avg"].device.type, "cpu")
            self.assertEqual(optimizer.state[parameter]["exp_avg_sq"].device.type, "cpu")

    def test_rejects_non_cpu_master_weights(self):
        args = self._inputs()
        if torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "remain on CPU"):
                cpu_paged_dynamic_capacity_swiglu_residual(
                    args[0], args[1], args[2].cuda(), args[3], args[4],
                    args[6], args[8], hidden_chunk_size=2,
                )

    def test_rejects_invalid_hidden_window(self):
        args = self._inputs()
        with self.assertRaisesRegex(ValueError, "hidden_chunk_size"):
            cpu_paged_dynamic_capacity_swiglu_residual(
                args[0], args[1], args[2], args[3], args[4], args[6], args[8],
                hidden_chunk_size=0,
            )


if __name__ == "__main__":
    unittest.main()
