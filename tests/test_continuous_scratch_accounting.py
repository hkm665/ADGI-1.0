import unittest

import torch

from build.continuous_scratch import count_sft_batch_tokens


class SFTTokenAccountingTests(unittest.TestCase):
    def test_counts_input_and_assistant_targets_separately(self):
        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 0], [1, 2, 3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]),
            "labels": torch.tensor([[-100, -100, 3, 4, -100], [-100, 2, 3, -100, -100]]),
        }
        self.assertEqual(count_sft_batch_tokens(batch), (7, 4))

    def test_empty_target_batch_has_zero_learning_budget(self):
        batch = {
            "attention_mask": torch.tensor([[1, 1, 0]]),
            "labels": torch.tensor([[-100, -100, -100]]),
        }
        self.assertEqual(count_sft_batch_tokens(batch), (2, 0))

    def test_padding_is_excluded_from_both_counts(self):
        batch = {
            "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]),
            "labels": torch.tensor([[-100, 5, -100, -100], [-100, 6, 7, -100]]),
        }
        self.assertEqual(count_sft_batch_tokens(batch), (5, 3))


if __name__ == "__main__":
    unittest.main()
