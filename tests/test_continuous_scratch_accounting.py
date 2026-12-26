import unittest

import torch

from build.continuous_scratch import count_sft_batch_tokens, select_training_examples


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

    def test_training_cap_samples_across_full_source_deterministically(self):
        examples = [{"language": "en", "index": i} for i in range(100)]
        selected = select_training_examples(examples, 12, seed=41)
        self.assertEqual(len(selected), 12)
        self.assertEqual(selected, select_training_examples(examples, 12, seed=41))
        self.assertNotEqual(selected, examples[:12])
        self.assertTrue(any(item["index"] >= 80 for item in selected))

    def test_training_selection_keeps_all_when_cap_is_zero_or_large(self):
        examples = [{"language": "zh", "index": i} for i in range(5)]
        self.assertEqual(select_training_examples(examples, 0), examples)
        self.assertEqual(select_training_examples(examples, 10), examples)

    def test_training_selection_rejects_invalid_seed(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            select_training_examples([1, 2, 3], 2, seed=True)


if __name__ == "__main__":
    unittest.main()
