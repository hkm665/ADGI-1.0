import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.chunked_dynamic_capacity_ffn import dynamic_capacity_swiglu_residual


@unittest.skipIf(torch is None, "PyTorch is required")
class DynamicCapacityExecutionTests(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(31415)
        dtype = torch.float64
        batch, width, hidden = 4, 8, 11
        residual = torch.randn(batch, width, dtype=dtype, requires_grad=True)
        x = torch.randn(batch, width, dtype=dtype, requires_grad=True)
        wg = torch.randn(hidden, width, dtype=dtype, requires_grad=True)
        wu = torch.randn(hidden, width, dtype=dtype, requires_grad=True)
        wd = torch.randn(width, hidden, dtype=dtype, requires_grad=True)
        logits = torch.randn(batch, 1, 3, dtype=dtype, requires_grad=True)
        valid = torch.ones(batch, 1, dtype=torch.bool)
        _, hard3, _, probs3 = route_capacity_levels(logits, valid, representation_width=width)
        return residual, x, wg, wu, wd, logits, hard3[:, 0, :], probs3[:, 0, :]

    @staticmethod
    def _dense(args):
        residual, x, wg, wu, wd, logits, hard, probabilities = args
        width = residual.shape[-1]
        coordinates = torch.arange(width, device=residual.device)
        capacities = torch.tensor([width // 4, width // 2, 3 * width // 4], device=residual.device)
        prefixes = coordinates.unsqueeze(0) < capacities.unsqueeze(1)
        soft = torch.einsum("bl,lr->br", probabilities, prefixes.to(probabilities.dtype))
        st = hard.to(probabilities.dtype) - soft.detach() + soft
        gate = F.linear(x * st, wg)
        up = F.linear(x * st, wu)
        delta = F.linear(F.silu(gate) * up, wd)
        return residual + st * delta

    def _assert_matches_dense(self, hidden_chunk_size):
        sparse_args, dense_args = self._inputs(), self._inputs()
        sparse = dynamic_capacity_swiglu_residual(
            sparse_args[0], sparse_args[1], sparse_args[2], sparse_args[3],
            sparse_args[4], sparse_args[6], sparse_args[7],
            hidden_chunk_size=hidden_chunk_size,
        )
        dense = self._dense(dense_args)
        torch.testing.assert_close(sparse, dense, rtol=1e-10, atol=1e-10)
        coeff = torch.linspace(0.2, 1.3, dense.numel(), dtype=dense.dtype).reshape_as(dense)
        (sparse * coeff).sum().backward()
        (dense * coeff).sum().backward()
        names = ("residual", "ffn_input", "gate_weight", "up_weight", "down_weight", "router_logits")
        for name, actual, expected in zip(names, sparse_args[:6], dense_args[:6]):
            with self.subTest(hidden_chunk_size=hidden_chunk_size, gradient=name):
                torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-9, atol=1e-9)

    def test_hidden_windows_match_dense_forward_and_all_gradients(self):
        for chunk_size in (1, 2, 3, 7, 32):
            self._assert_matches_dense(chunk_size)

    def test_inactive_eligible_coordinates_retain_router_gradient(self):
        args = self._inputs()
        output = dynamic_capacity_swiglu_residual(
            args[0], args[1], args[2], args[3], args[4], args[6], args[7],
            hidden_chunk_size=2,
        )
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(args[5].grad).all())
        self.assertGreater(float(args[5].grad.abs().sum()), 0.0)

    def test_sparse_api_rejects_non_prefix_masks(self):
        args = self._inputs()
        bad = args[6].clone()
        bad[0, 0] = False
        bad[0, 1] = True
        with self.assertRaisesRegex(ValueError, "prefix"):
            dynamic_capacity_swiglu_residual(
                args[0], args[1], args[2], args[3], args[4], bad, args[7],
                hidden_chunk_size=2,
            )

    def test_sparse_api_rejects_invalid_hidden_window(self):
        args = self._inputs()
        with self.assertRaisesRegex(ValueError, "hidden_chunk_size"):
            dynamic_capacity_swiglu_residual(
                args[0], args[1], args[2], args[3], args[4], args[6], args[7],
                hidden_chunk_size=0,
            )


if __name__ == "__main__":
    unittest.main()
