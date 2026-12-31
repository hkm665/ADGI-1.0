import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.experimental_capacity_router import route_capacity_levels


@unittest.skipIf(torch is None, "PyTorch is required")
class CapacityRouterMechanicsTests(unittest.TestCase):
    def test_exact_mean_budget_and_expected_histogram_for_even_valid_count(self):
        logits = torch.tensor([[[3.0, 0.0, -1.0], [0.0, 1.0, 2.0],
                                [1.0, 2.0, 0.0], [0.0, 2.0, 1.0]]])
        valid = torch.ones(1, 4, dtype=torch.bool)
        levels, hard, st, probs = route_capacity_levels(logits, valid, representation_width=16)
        counts = torch.bincount(levels[0], minlength=3)
        self.assertEqual(counts.tolist(), [2, 0, 2])
        self.assertEqual(int(hard.sum().item()), 4 * 8)
        self.assertTrue(torch.equal(hard, st.bool()))
        self.assertTrue(torch.all((st == 0) | (st == 1)).item())

    def test_odd_valid_count_assigns_one_middle_level_and_exact_mean(self):
        logits = torch.randn(2, 5, 3)
        valid = torch.tensor([[True, True, True, True, True],
                              [True, False, True, False, True]])
        levels, hard, _, _ = route_capacity_levels(logits, valid, representation_width=16)
        for row in range(2):
            count = int(valid[row].sum())
            active = int(hard[row].sum())
            self.assertEqual(active, count * 8)
            counts = torch.bincount(levels[row, valid[row]], minlength=3)
            self.assertEqual(counts.tolist(), [count // 2, count % 2, count // 2])

    def test_padding_has_no_capacity_and_no_router_gradient(self):
        logits = torch.randn(1, 4, 3, requires_grad=True)
        valid = torch.tensor([[True, False, True, False]])
        levels, hard, st, _ = route_capacity_levels(logits, valid, representation_width=16)
        self.assertTrue(torch.equal(levels[~valid], torch.full_like(levels[~valid], -1)))
        self.assertEqual(int(hard[~valid].sum().item()), 0)
        loss = (st * torch.randn_like(st)).sum()
        grad = torch.autograd.grad(loss, logits)[0]
        torch.testing.assert_close(grad[~valid], torch.zeros_like(grad[~valid]), rtol=0, atol=0)

    def test_router_gradient_is_finite_and_nonzero(self):
        torch.manual_seed(20261231)
        logits = torch.randn(2, 7, 3, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[True] * 7, [True, True, True, True, False, False, False]])
        _, _, st, _ = route_capacity_levels(logits, valid, representation_width=16)
        signal = torch.randn_like(st)
        loss = (st * signal).sum()
        grad = torch.autograd.grad(loss, logits)[0]
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertGreater(float(grad.abs().sum().item()), 0.0)

    def test_tied_scores_are_deterministic(self):
        logits = torch.zeros(1, 6, 3)
        valid = torch.ones(1, 6, dtype=torch.bool)
        first = route_capacity_levels(logits, valid, representation_width=16)[0]
        second = route_capacity_levels(logits, valid, representation_width=16)[0]
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.tolist(), [[0, 0, 0, 2, 2, 2]])

    def test_empty_batch_is_safe(self):
        logits = torch.randn(2, 3, 3, requires_grad=True)
        valid = torch.zeros(2, 3, dtype=torch.bool)
        levels, hard, st, _ = route_capacity_levels(logits, valid, representation_width=16)
        self.assertTrue(torch.equal(levels, torch.full_like(levels, -1)))
        self.assertEqual(int(hard.sum().item()), 0)
        self.assertEqual(float(st.sum().item()), 0.0)

    def test_rejects_invalid_width_temperature_and_mask(self):
        logits = torch.zeros(1, 2, 3)
        valid = torch.ones(1, 2, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "divisible by four"):
            route_capacity_levels(logits, valid, representation_width=15)
        with self.assertRaisesRegex(ValueError, "temperature"):
            route_capacity_levels(logits, valid, representation_width=16, temperature=0)
        with self.assertRaisesRegex(ValueError, "bool dtype"):
            route_capacity_levels(logits, valid.to(torch.int64), representation_width=16)


if __name__ == "__main__":
    unittest.main()
