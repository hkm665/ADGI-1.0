import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("context bottleneck tests require PyTorch")

from adgi.experimental_context_bottleneck import LearnedContextBottleneck


class LearnedContextBottleneckTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        self.module = LearnedContextBottleneck(
            d_model=16, num_slots=3, n_heads=4
        )
        self.module.eval()

    def test_compresses_each_row_to_fixed_number_of_slots(self):
        states = torch.randn(2, 11, 16)
        result = self.module(states)
        self.assertEqual(tuple(result.shape), (2, 3, 16))
        self.assertTrue(torch.isfinite(result).all())

    def test_masked_positions_cannot_change_compressed_memory(self):
        states = torch.randn(2, 7, 16)
        mask = torch.tensor([
            [True, True, True, False, False, False, False],
            [True, True, False, False, False, False, False],
        ])
        changed = states.clone()
        changed[~mask] = torch.randn_like(changed[~mask]) * 1000
        with torch.no_grad():
            first = self.module(states, valid_mask=mask)
            second = self.module(changed, valid_mask=mask)
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_batch_rows_are_independent(self):
        states = torch.randn(2, 6, 16)
        changed = states.clone()
        changed[1] = torch.randn_like(changed[1]) * 100
        with torch.no_grad():
            first = self.module(states)
            second = self.module(changed)
        self.assertTrue(torch.allclose(first[0], second[0], atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(first[1], second[1]))

    def test_gradients_reach_context_and_compressor_parameters(self):
        states = torch.randn(2, 8, 16, requires_grad=True)
        memory = self.module(states)
        memory.square().mean().backward()
        self.assertIsNotNone(states.grad)
        self.assertGreater(states.grad.abs().sum().item(), 0.0)
        for parameter in self.module.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_strict_state_dict_roundtrip(self):
        states = torch.randn(2, 5, 16)
        first = self.module(states)
        restored = LearnedContextBottleneck(d_model=16, num_slots=3, n_heads=4)
        restored.load_state_dict(self.module.state_dict(), strict=True)
        restored.eval()
        second = restored(states)
        self.assertTrue(torch.equal(first, second))

    def test_rejects_invalid_masks_and_empty_context_rows(self):
        states = torch.randn(2, 5, 16)
        with self.assertRaisesRegex(TypeError, "boolean tensor"):
            self.module(states, valid_mask=torch.ones(2, 5))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.module(states, valid_mask=torch.ones(2, 4, dtype=torch.bool))
        empty = torch.tensor([
            [True, True, False, False, False],
            [False, False, False, False, False],
        ])
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.module(states, valid_mask=empty)

    def test_rejects_invalid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            LearnedContextBottleneck(d_model=15, num_slots=3, n_heads=4)
        with self.assertRaisesRegex(ValueError, "d_model"):
            LearnedContextBottleneck(d_model=0, num_slots=3, n_heads=1)


if __name__ == "__main__":
    unittest.main()
