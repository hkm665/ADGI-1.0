import unittest
import random
import tempfile
from pathlib import Path

import torch

from build.continuous_scratch import (capture_rng_state, restore_rng_state, save_checkpoint_atomic, count_sft_batch_tokens, has_sft_targets, select_training_examples)


class SFTTokenAccountingTests(unittest.TestCase):
    def test_atomic_checkpoint_write_leaves_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "m.pt"
            save_checkpoint_atomic({"step": 7, "weights": torch.tensor([1.0, 2.0])}, checkpoint)
            restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(restored["step"], 7)
            self.assertTrue(torch.equal(restored["weights"], torch.tensor([1.0, 2.0])))
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()), ["m.pt"])

    def test_checkpoint_rng_restore_replays_python_and_torch_streams(self):
        random.seed(123)
        torch.manual_seed(456)
        state = capture_rng_state()
        expected_python = random.random()
        expected_torch = torch.rand(4)
        restore_rng_state(state)
        self.assertEqual(random.random(), expected_python)
        self.assertTrue(torch.equal(torch.rand(4), expected_torch))

    def test_checkpoint_rng_state_rejects_missing_streams(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            restore_rng_state({"python": random.getstate()})

    def test_counts_input_and_assistant_targets_separately(self):
        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 0], [1, 2, 3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]),
            "labels": torch.tensor([[-100, -100, 3, 4, -100], [-100, 2, 3, -100, -100]]),
        }
        self.assertEqual(count_sft_batch_tokens(batch), (7, 4))

    def test_target_counter_excludes_unscored_position_zero(self):
        batch = {
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "labels": torch.tensor([[99, 5, -100]]),
        }
        # The causal loss uses labels[:, 1:], so the label at index zero is not trained.
        self.assertEqual(count_sft_batch_tokens(batch), (3, 1))

    def test_empty_target_batch_has_zero_learning_budget(self):
        batch = {
            "attention_mask": torch.tensor([[1, 1, 0]]),
            "labels": torch.tensor([[-100, -100, -100]]),
        }
        self.assertEqual(count_sft_batch_tokens(batch), (2, 0))

    def test_empty_target_batch_is_not_trainable(self):
        empty = {
            "attention_mask": torch.tensor([[1, 1, 0]]),
            "labels": torch.tensor([[-100, -100, -100]]),
        }
        valid = {
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "labels": torch.tensor([[-100, 7, 8]]),
        }
        self.assertFalse(has_sft_targets(empty))
        self.assertTrue(has_sft_targets(valid))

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
