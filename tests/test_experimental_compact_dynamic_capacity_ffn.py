import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_capacity_router import route_capacity_levels
from adgi.experimental_dynamic_capacity_ffn import dense_st_swiglu_residual
from adgi.experimental_compact_dynamic_capacity_ffn import (
    compact_st_swiglu_residual,
    compact_router_st_swiglu_residual,
    compact_grouped_coordinate_vjp_swiglu_residual,
)
from adgi.experimental_sparse_ffn import block_sparse_swiglu_residual


@unittest.skipIf(torch is None, "PyTorch is required")
class CompactDynamicCapacityFFNTests(unittest.TestCase):
    def _fixture(self):
        torch.manual_seed(20261231)
        batch, sequence, width, hidden = 2, 5, 16, 24
        residual = torch.randn(batch, sequence, width, dtype=torch.float64, requires_grad=True)
        ffn_input = torch.randn(batch, sequence, width, dtype=torch.float64, requires_grad=True)
        gate = (torch.randn(hidden, width, dtype=torch.float64) / 4).requires_grad_()
        up = (torch.randn(hidden, width, dtype=torch.float64) / 4).requires_grad_()
        down = (torch.randn(width, hidden, dtype=torch.float64) / 4).requires_grad_()
        logits = torch.randn(batch, sequence, 3, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[True] * 5, [True, True, True, False, False]])
        _, hard, st, _ = route_capacity_levels(logits, valid, representation_width=width)
        return residual, ffn_input, gate, up, down, logits, valid, hard, st

    def test_compact_forward_matches_dense_and_fixed_mask_references(self):
        residual, x, gate, up, down, _, _, hard, st = self._fixture()
        compact = compact_st_swiglu_residual(residual, x, gate, up, down, hard, st)
        dense = dense_st_swiglu_residual(residual, x, gate, up, down, st)
        fixed = block_sparse_swiglu_residual(
            residual, x, gate, up, down,
            hard.reshape(*hard.shape[:2], -1), block_size=1,
        )
        torch.testing.assert_close(compact, dense, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(compact, fixed, rtol=1e-10, atol=1e-10)
        self.assertTrue(torch.equal(compact[~hard], residual[~hard]))

    def test_compact_custom_backward_matches_dense_st_gradients_including_router(self):
        values = self._fixture()
        residual, x, gate, up, down, logits, _, hard, st = values
        probe = torch.randn_like(residual)
        compact = compact_st_swiglu_residual(residual, x, gate, up, down, hard, st)
        compact_loss = (compact * probe).sum()
        st_mask_grad = torch.autograd.grad(compact_loss, st, retain_graph=True)[0]
        self.assertTrue(torch.equal(st_mask_grad[..., 12:], torch.zeros_like(st_mask_grad[..., 12:])))
        compact_grads = torch.autograd.grad(
            compact_loss, (residual, x, gate, up, down, logits)
        )

        values2 = self._fixture()
        r2, x2, g2, u2, d2, logits2, _, hard2, st2 = values2
        dense = dense_st_swiglu_residual(r2, x2, g2, u2, d2, st2)
        dense_grads = torch.autograd.grad(
            (dense * probe).sum(), (r2, x2, g2, u2, d2, logits2)
        )
        torch.testing.assert_close(compact, dense, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(compact_grads, dense_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)

    def test_direct_probability_vjp_matches_dense_router_gradients(self):
        values = self._fixture()
        residual, x, gate, up, down, logits, _, hard, st = values
        _, _, _, probabilities = route_capacity_levels(
            logits, torch.tensor([[True] * 5, [True, True, True, False, False]]),
            representation_width=16,
        )
        probe = torch.randn_like(residual)
        compact = compact_router_st_swiglu_residual(
            residual, x, gate, up, down, hard, probabilities
        )
        compact_grads = torch.autograd.grad(
            (compact * probe).sum(), (residual, x, gate, up, down, logits)
        )

        values2 = self._fixture()
        r2, x2, g2, u2, d2, logits2, _, _, st2 = values2
        dense = dense_st_swiglu_residual(r2, x2, g2, u2, d2, st2)
        dense_grads = torch.autograd.grad(
            (dense * probe).sum(), (r2, x2, g2, u2, d2, logits2)
        )
        torch.testing.assert_close(compact, dense, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(compact_grads, dense_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)

    def test_grouped_coordinate_vjp_matches_dense_and_direct_probability_paths(self):
        values = self._fixture()
        residual, x, gate, up, down, logits, _, hard, st = values
        probe = torch.randn_like(residual)
        grouped = compact_grouped_coordinate_vjp_swiglu_residual(
            residual, x, gate, up, down, hard, st
        )
        grouped_grads = torch.autograd.grad(
            (grouped * probe).sum(), (residual, x, gate, up, down, logits)
        )

        values2 = self._fixture()
        r2, x2, g2, u2, d2, logits2, valid2, hard2, st2 = values2
        _, _, _, probs2 = route_capacity_levels(logits2, valid2, representation_width=16)
        direct = compact_router_st_swiglu_residual(r2, x2, g2, u2, d2, hard2, probs2)
        direct_grads = torch.autograd.grad(
            (direct * probe).sum(), (r2, x2, g2, u2, d2, logits2)
        )

        values3 = self._fixture()
        r3, x3, g3, u3, d3, logits3, _, _, st3 = values3
        dense = dense_st_swiglu_residual(r3, x3, g3, u3, d3, st3)
        dense_grads = torch.autograd.grad(
            (dense * probe).sum(), (r3, x3, g3, u3, d3, logits3)
        )
        torch.testing.assert_close(grouped, direct, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(grouped, dense, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(grouped_grads, direct_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
        for actual, expected in zip(grouped_grads, dense_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)

    def test_low_hard_capacity_keeps_router_vjp_for_inactive_eligible_coordinates(self):
        # The hard forward route activates only R/4 coordinates, but the
        # soft three-level router still assigns probability to R/2 and 3R/4.
        # Coordinates [R/4, 3R/4) must therefore contribute to dL/dp.
        torch.manual_seed(731)
        batch, sequence, width, hidden = 1, 2, 8, 12
        residual = torch.randn(batch, sequence, width, dtype=torch.float64, requires_grad=True)
        x = torch.randn_like(residual, requires_grad=True)
        gate = (torch.randn(hidden, width, dtype=torch.float64) / 3).requires_grad_()
        up = (torch.randn(hidden, width, dtype=torch.float64) / 3).requires_grad_()
        down = (torch.randn(width, hidden, dtype=torch.float64) / 3).requires_grad_()
        hard = torch.zeros_like(residual, dtype=torch.bool)
        hard[..., : width // 4] = True
        probabilities = torch.tensor(
            [[[0.55, 0.30, 0.15], [0.60, 0.25, 0.15]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        coordinates = torch.arange(width)
        capacities = torch.tensor([width // 4, width // 2, 3 * width // 4])
        prefixes = coordinates.unsqueeze(0) < capacities.unsqueeze(1)
        soft = torch.einsum("btl,lr->btr", probabilities, prefixes.to(torch.float64))
        st = hard.to(torch.float64) - soft.detach() + soft
        probe = torch.randn_like(residual)

        direct = compact_router_st_swiglu_residual(
            residual, x, gate, up, down, hard, probabilities
        )
        direct_prob_grad = torch.autograd.grad(
            (direct * probe).sum(), probabilities, retain_graph=True
        )[0]

        dense = dense_st_swiglu_residual(residual, x, gate, up, down, st)
        dense_prob_grad = torch.autograd.grad(
            (dense * probe).sum(), probabilities
        )[0]
        torch.testing.assert_close(direct_prob_grad, dense_prob_grad, rtol=1e-10, atol=1e-10)

        # Isolate the coordinate contribution from the hard-inactive but
        # soft-eligible region. It must be nonzero for this deterministic case.
        residual_ref = residual.detach().clone().requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        gate_ref = gate.detach().clone().requires_grad_()
        up_ref = up.detach().clone().requires_grad_()
        down_ref = down.detach().clone().requires_grad_()
        st_ref = st.detach().clone().requires_grad_()
        dense_ref = dense_st_swiglu_residual(
            residual_ref, x_ref, gate_ref, up_ref, down_ref, st_ref
        )
        mask_grad = torch.autograd.grad((dense_ref * probe).sum(), st_ref)[0]
        inactive_eligible = mask_grad[..., width // 4 : 3 * width // 4]
        self.assertGreater(inactive_eligible.abs().sum().item(), 1e-10)

    def test_direct_probability_vjp_zero_capacity_is_identity(self):
        residual = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
        x = torch.randn_like(residual, requires_grad=True)
        gate = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        up = torch.randn_like(gate, requires_grad=True)
        down = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        hard = torch.zeros_like(residual, dtype=torch.bool)
        logits = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
        probabilities = torch.softmax(logits, dim=-1)
        output = compact_router_st_swiglu_residual(
            residual, x, gate, up, down, hard, probabilities
        )
        self.assertTrue(torch.equal(output, residual))
        grads = torch.autograd.grad(output.sum(), (residual, x, gate, up, down, logits))
        torch.testing.assert_close(grads[0], torch.ones_like(residual), rtol=0, atol=0)
        for grad in grads[1:]:
            self.assertTrue(torch.equal(grad, torch.zeros_like(grad)))

    def test_direct_probability_vjp_rejects_unnormalized_probabilities(self):
        residual = torch.randn(1, 2, 8, dtype=torch.float64)
        x = torch.randn_like(residual)
        gate = torch.randn(4, 8, dtype=torch.float64)
        up = torch.randn_like(gate)
        down = torch.randn(8, 4, dtype=torch.float64)
        hard = torch.zeros_like(residual, dtype=torch.bool)
        probabilities = torch.full((1, 2, 3), 0.2, dtype=torch.float64, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            compact_router_st_swiglu_residual(
                residual, x, gate, up, down, hard, probabilities
            )

    def test_direct_probability_vjp_rejects_non_prefix_capacity(self):
        residual = torch.randn(1, 2, 8, dtype=torch.float64)
        x = torch.randn_like(residual)
        gate = torch.randn(4, 8, dtype=torch.float64)
        up = torch.randn_like(gate)
        down = torch.randn(8, 4, dtype=torch.float64)
        hard = torch.zeros_like(residual, dtype=torch.bool)
        hard[..., 1:3] = True  # valid capacity count, but not a prefix
        probabilities = torch.full((1, 2, 3), 1 / 3, dtype=torch.float64, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "nested prefixes"):
            compact_router_st_swiglu_residual(
                residual, x, gate, up, down, hard, probabilities
            )

    def test_fixed_mask_uses_compact_backward_and_matches_dense_gradients(self):
        torch.manual_seed(41)
        residual = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
        x = torch.randn_like(residual, requires_grad=True)
        gate = (torch.randn(24, 16, dtype=torch.float64) / 4).requires_grad_()
        up = (torch.randn(24, 16, dtype=torch.float64) / 4).requires_grad_()
        down = (torch.randn(16, 24, dtype=torch.float64) / 4).requires_grad_()
        hard = torch.zeros_like(residual, dtype=torch.bool)
        hard[..., :8] = True
        fixed_st = hard.to(torch.float64)
        probe = torch.randn_like(residual)

        compact = compact_st_swiglu_residual(residual, x, gate, up, down, hard, fixed_st)
        compact_grads = torch.autograd.grad(
            (compact * probe).sum(), (residual, x, gate, up, down)
        )

        residual_ref = residual.detach().clone().requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        gate_ref = gate.detach().clone().requires_grad_()
        up_ref = up.detach().clone().requires_grad_()
        down_ref = down.detach().clone().requires_grad_()
        dense = dense_st_swiglu_residual(
            residual_ref, x_ref, gate_ref, up_ref, down_ref, fixed_st
        )
        dense_grads = torch.autograd.grad(
            (dense * probe).sum(), (residual_ref, x_ref, gate_ref, up_ref, down_ref)
        )
        torch.testing.assert_close(compact, dense, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(compact_grads, dense_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)

        self.assertTrue(torch.equal(compact_grads[1][..., 8:], torch.zeros_like(compact_grads[1][..., 8:])))
        self.assertTrue(torch.equal(compact_grads[2][..., 8:], torch.zeros_like(compact_grads[2][..., 8:])))
        self.assertTrue(torch.equal(compact_grads[3][..., 8:], torch.zeros_like(compact_grads[3][..., 8:])))
        self.assertTrue(torch.equal(compact_grads[4][8:, :], torch.zeros_like(compact_grads[4][8:, :])))

    def test_empty_capacity_is_exact_identity_with_residual_gradient(self):
        residual = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
        x = torch.randn_like(residual, requires_grad=True)
        gate = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        up = torch.randn_like(gate, requires_grad=True)
        down = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        hard = torch.zeros_like(residual, dtype=torch.bool)
        st = hard.to(torch.float64).requires_grad_()
        output = compact_st_swiglu_residual(residual, x, gate, up, down, hard, st)
        self.assertTrue(torch.equal(output, residual))
        grads = torch.autograd.grad(output.sum(), (residual, st))
        torch.testing.assert_close(grads[0], torch.ones_like(residual), rtol=0, atol=0)
        self.assertTrue(torch.isfinite(grads[1]).all().item())

    def test_rejects_router_mask_outside_three_quarter_support(self):
        residual = torch.randn(1, 2, 8, dtype=torch.float64)
        x = torch.randn_like(residual)
        gate = torch.randn(4, 8, dtype=torch.float64)
        up = torch.randn_like(gate)
        down = torch.randn(8, 4, dtype=torch.float64)
        hard = torch.zeros_like(residual, dtype=torch.bool)
        hard[..., -1] = True
        st = hard.to(torch.float64).requires_grad_()
        with self.assertRaisesRegex(ValueError, "3/4-capacity support"):
            compact_st_swiglu_residual(residual, x, gate, up, down, hard, st)

    def test_rejects_mask_forward_mismatch_and_non_boolean_hard_mask(self):
        residual = torch.randn(1, 2, 8)
        x = torch.randn_like(residual)
        gate, up, down = torch.randn(4, 8), torch.randn(4, 8), torch.randn(8, 4)
        hard = torch.ones_like(residual, dtype=torch.bool)
        st = torch.zeros_like(residual)
        with self.assertRaisesRegex(ValueError, "equal"):
            compact_st_swiglu_residual(residual, x, gate, up, down, hard, st)
        with self.assertRaisesRegex(TypeError, "bool"):
            compact_st_swiglu_residual(residual, x, gate, up, down, hard.float(), hard.float())


    def test_direct_probability_vjp_reduces_saved_autograd_tensor_bytes(self):
        residual, x, gate, up, down, logits, valid, hard, st = self._fixture()
        _, _, _, probabilities = route_capacity_levels(
            logits, valid, representation_width=residual.shape[-1]
        )

        def saved_bytes(call):
            sizes = []
            def pack(tensor):
                sizes.append(tensor.numel() * tensor.element_size())
                return tensor
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                output = call()
            return sum(sizes), output

        coordinate_bytes, coordinate_output = saved_bytes(
            lambda: compact_st_swiglu_residual(residual, x, gate, up, down, hard, st)
        )
        direct_bytes, direct_output = saved_bytes(
            lambda: compact_router_st_swiglu_residual(
                residual, x, gate, up, down, hard, probabilities
            )
        )
        torch.testing.assert_close(coordinate_output, direct_output, rtol=1e-10, atol=1e-10)
        expected_reduction = residual.numel() * (
            residual.element_size() + st.element_size()
        )
        observed_reduction = coordinate_bytes - direct_bytes
        self.assertGreaterEqual(observed_reduction, expected_reduction)
        self.assertGreater(direct_bytes, 0)


if __name__ == "__main__":
    unittest.main()
