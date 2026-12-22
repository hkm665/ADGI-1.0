import unittest

import torch

from scripts.native_transformer_trained_parent_growth_pilot import (
    OPERATIONS,
    PARENT_ACCURACY_THRESHOLD,
    MAX_PARENT_UPDATES,
    make_batch,
    make_config,
)


class TrainedParentGrowthPilotTests(unittest.TestCase):
    def test_pilot_uses_a_48_layer_parent_and_fixed_threshold(self):
        config = make_config()
        self.assertEqual(config.n_layers, 48)
        self.assertEqual(config.d_model, 32)
        self.assertEqual(config.max_seq_len, 4)
        self.assertEqual(PARENT_ACCURACY_THRESHOLD, 0.90)
        self.assertEqual(MAX_PARENT_UPDATES, 256)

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


if __name__ == "__main__":
    unittest.main()
