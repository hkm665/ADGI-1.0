import unittest
import torch
from scripts.evaluate_native_dialogue_sft import filter_sampling_logits


class DialogueSamplingTests(unittest.TestCase):
    def test_top_k_retains_only_highest_k_logits(self):
        logits = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        filtered = filter_sampling_logits(logits, top_k=2, top_p=1.0)
        self.assertEqual(torch.isfinite(filtered).tolist(), [False, False, False, True, True])

    def test_nucleus_filter_keeps_top_token_and_removes_tail(self):
        logits = torch.tensor([5.0, 4.0, 3.0, 2.0])
        filtered = filter_sampling_logits(logits, top_k=4, top_p=0.8)
        self.assertTrue(torch.isfinite(filtered[0]))
        self.assertLess(int(torch.isfinite(filtered).sum()), 4)

    def test_invalid_sampling_settings_rejected(self):
        with self.assertRaises(ValueError):
            filter_sampling_logits(torch.ones(4), top_k=0, top_p=0.9)
        with self.assertRaises(ValueError):
            filter_sampling_logits(torch.ones(4), top_k=2, top_p=0)


if __name__ == "__main__":
    unittest.main()
