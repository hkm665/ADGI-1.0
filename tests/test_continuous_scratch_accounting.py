import unittest
import random
import tempfile
from pathlib import Path

import torch

from build.continuous_scratch import (StatefulRandomSampler, cap_sft_batch_targets, capture_rng_state, restore_rng_state, save_checkpoint_atomic, count_sft_batch_tokens, grad_scaler_skipped_step, has_sft_targets, select_training_examples, validate_training_dataset)


class SFTTokenAccountingTests(unittest.TestCase):
    def test_grad_scaler_scale_drop_means_optimizer_step_was_skipped(self):
        self.assertTrue(grad_scaler_skipped_step(65536.0, 32768.0))
        self.assertFalse(grad_scaler_skipped_step(32768.0, 32768.0))
        self.assertFalse(grad_scaler_skipped_step(32768.0, 65536.0))

    def test_training_dataset_preflight_accepts_valid_configuration(self):
        self.assertIsNone(validate_training_dataset(
            100, 12000, token_budget=500000, warmup_steps=200, batch_size=8
        ))

    def test_training_dataset_preflight_rejects_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            validate_training_dataset(
                0, 0, token_budget=1000, warmup_steps=10, batch_size=4
            )

    def test_training_dataset_preflight_rejects_no_supervised_targets(self):
        with self.assertRaisesRegex(ValueError, "no scored assistant targets"):
            validate_training_dataset(
                10, 0, token_budget=1000, warmup_steps=10, batch_size=4
            )

    def test_training_dataset_preflight_rejects_nonpositive_schedule_values(self):
        for kwargs, message in [
            ({"token_budget": 0, "warmup_steps": 10, "batch_size": 4}, "token_budget"),
            ({"token_budget": 1000, "warmup_steps": 0, "batch_size": 4}, "warmup_steps"),
            ({"token_budget": 1000, "warmup_steps": 10, "batch_size": 0}, "batch_size"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    validate_training_dataset(10, 100, **kwargs)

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

    def test_sampler_checkpoint_restores_remaining_order_and_next_epoch(self):
        original = StatefulRandomSampler(list(range(20)), seed=123)
        iterator = iter(original)
        consumed = [next(iterator) for _ in range(5)]
        state = original.state_dict()
        expected_remainder = list(iterator)
        expected_next_epoch = list(original)

        restored = StatefulRandomSampler(list(range(20)), seed=999)
        restored.load_state_dict(state)
        self.assertEqual(list(restored), expected_remainder)
        self.assertEqual(list(restored), expected_next_epoch)
        self.assertEqual(len(set(consumed + expected_remainder)), 20)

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

    def test_final_batch_is_capped_to_remaining_target_budget(self):
        batch = {
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1]]),
            "labels": torch.tensor([[-100, 10, 11, 12, 13]]),
        }
        self.assertEqual(cap_sft_batch_targets(batch, 2), 2)
        self.assertEqual(count_sft_batch_tokens(batch), (5, 2))
        self.assertEqual(batch["labels"].tolist(), [[-100, 10, 11, -100, -100]])

    def test_target_budget_cap_rejects_invalid_limits(self):
        batch = {"labels": torch.tensor([[-100, 1]]), "attention_mask": torch.tensor([[1, 1]])}
        for invalid in (-1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    cap_sft_batch_targets(batch, invalid)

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
