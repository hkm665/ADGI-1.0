import unittest

import torch

from scripts.context_seed_orthogonality_diagnostic import canonical_batch_indices


class CanonicalBatchOrderTests(unittest.TestCase):
    def setUp(self):
        self.targets = torch.tensor([20] * 16 + [30] * 16)

    def test_all_orders_preserve_exact_balanced_batch_multiset(self):
        expected = sorted(range(32))
        for mode in ("grouped", "interleaved", "interleaved_reverse", "block_2", "block_2_reverse", "block_4", "block_4_reverse", "block_8", "block_8_reverse", "balanced_shuffle"):
            with self.subTest(mode=mode):
                order = canonical_batch_indices(self.targets, mode)
                self.assertEqual(sorted(order.tolist()), expected)
                reordered = self.targets.index_select(0, order)
                self.assertEqual(int((reordered == 20).sum()), 16)
                self.assertEqual(int((reordered == 30).sum()), 16)

    def test_order_modes_have_distinct_class_layouts(self):
        layouts = {
            mode: tuple(self.targets.index_select(
                0, canonical_batch_indices(self.targets, mode)
            ).tolist())
            for mode in ("grouped", "interleaved", "interleaved_reverse", "block_4", "balanced_shuffle")
        }
        self.assertEqual(len(set(layouts.values())), len(layouts))

    def test_balanced_shuffle_is_deterministic(self):
        first = canonical_batch_indices(self.targets, "balanced_shuffle")
        second = canonical_batch_indices(self.targets, "balanced_shuffle")
        self.assertTrue(torch.equal(first, second))

    def test_unbalanced_batch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "balanced classes"):
            canonical_batch_indices(torch.tensor([20] * 15 + [30] * 17), "interleaved")


if __name__ == "__main__":
    unittest.main()
