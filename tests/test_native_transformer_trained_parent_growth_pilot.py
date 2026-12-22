import unittest

import torch

from scripts.native_transformer_trained_parent_growth_pilot import (
    OPERATIONS,
    PARENT_ACCURACY_THRESHOLD,
    MAX_PARENT_UPDATES,
    DEFAULT_SEEDS,
    make_batch,
    make_config,
    state_tree_sha256,
)


class TrainedParentGrowthPilotTests(unittest.TestCase):
    def test_pilot_uses_a_48_layer_parent_and_fixed_threshold(self):
        config = make_config()
        self.assertEqual(config.n_layers, 48)
        self.assertEqual(config.d_model, 32)
        self.assertEqual(config.max_seq_len, 4)
        self.assertEqual(PARENT_ACCURACY_THRESHOLD, 0.90)
        self.assertEqual(MAX_PARENT_UPDATES, 256)
        self.assertEqual(len(DEFAULT_SEEDS), 8)
        self.assertEqual(len(set(DEFAULT_SEEDS)), 8)

    def test_old_task_batch_has_one_scored_target_and_valid_modular_answer(self):
        batch = make_batch(1234, 64)
        self.assertEqual(batch["input_ids"].shape, (64, 3))
        self.assertEqual(batch["labels"].shape, (64, 3))
        self.assertTrue(torch.all(batch["labels"][:, :2] == -100))
        self.assertTrue(torch.equal(batch["labels"][:, 2], batch["input_ids"][:, 2]))
        for row in batch["input_ids"].tolist():
            operation_token, value, target = row
            expected = 16 + ((value - 16 + OPERATIONS[operation_token]) % 16)
            self.assertEqual(target, expected)

    def test_pilot_batches_are_deterministic_for_a_seed(self):
        first = make_batch(77, 16)
        second = make_batch(77, 16)
        self.assertTrue(torch.equal(first["input_ids"], second["input_ids"]))
        self.assertTrue(torch.equal(first["labels"], second["labels"]))

    def test_state_tree_fingerprint_is_stable_and_sensitive_to_tensor_values(self):
        first = {
            "weights": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "optimizer": {"step": torch.tensor(7.0), "count": 3},
        }
        reordered = {
            "optimizer": {"count": 3, "step": torch.tensor(7.0)},
            "weights": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        }
        changed = {
            "weights": torch.tensor([[1.0, 2.0], [3.0, 4.001]]),
            "optimizer": {"step": torch.tensor(7.0), "count": 3},
        }
        self.assertEqual(state_tree_sha256(first), state_tree_sha256(reordered))
        self.assertNotEqual(state_tree_sha256(first), state_tree_sha256(changed))


if __name__ == "__main__":
    unittest.main()
