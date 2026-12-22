import random
import unittest

import torch

from scripts.native_transformer_growth_rule_generalization import (
    OPERATIONS,
    make_rule_batch,
)


class GrowthRuleGeneralizationDataTests(unittest.TestCase):
    def test_batch_is_deterministic_and_has_expected_shapes(self):
        left = make_rule_batch(random.Random(41), 16, range(16, 24))
        right = make_rule_batch(random.Random(41), 16, range(16, 24))
        self.assertTrue(torch.equal(left["input_ids"], right["input_ids"]))
        self.assertTrue(torch.equal(left["labels"], right["labels"]))
        self.assertEqual(tuple(left["input_ids"].shape), (16, 10))
        self.assertEqual(tuple(left["labels"].shape), (16, 10))

    def test_rule_tokens_generate_the_declared_modular_transitions(self):
        batch = make_rule_batch(random.Random(7), 64, range(16, 24))
        for row in batch["input_ids"].tolist():
            rule_token, start, *continuation = row
            self.assertIn(rule_token, OPERATIONS)
            self.assertIn(start, range(16, 24))
            value = start
            expected = []
            for _ in range(8):
                value = 16 + ((value - 16 + OPERATIONS[rule_token]) % 16)
                expected.append(value)
            self.assertEqual(continuation, expected)

    def test_only_random_initial_value_target_is_masked(self):
        batch = make_rule_batch(random.Random(13), 8, range(24, 32))
        labels = batch["labels"]
        self.assertTrue(torch.all(labels[:, 1] == -100).item())
        self.assertTrue(torch.all(labels[:, 0] == batch["input_ids"][:, 0]).item())
        self.assertTrue(torch.equal(labels[:, 2:], batch["input_ids"][:, 2:]))
        self.assertEqual(int(labels[:, 1:].ne(-100).sum().item()), 8 * 8)

    def test_validation_initial_values_are_disjoint_from_training_range(self):
        batch = make_rule_batch(random.Random(17), 128, range(24, 32))
        starts = batch["input_ids"][:, 1]
        self.assertTrue(torch.all((starts >= 24) & (starts <= 31)).item())


if __name__ == "__main__":
    unittest.main()
