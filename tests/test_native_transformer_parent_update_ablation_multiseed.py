import unittest
import torch
from scripts.native_transformer_parent_update_ablation_multiseed import batch_summary

class MultiSeedCounterfactualTests(unittest.TestCase):
    def test_batch_summary_is_repeatable_and_auditable(self):
        batch = {
            "input_ids": torch.tensor([[4, 16, 17], [5, 25, 27]]),
            "labels": torch.tensor([[-100, -100, 17], [-100, -100, 27]]),
        }
        first = batch_summary(batch, 254)
        second = batch_summary(batch, 254)
        self.assertEqual(first["batch_sha256"], second["batch_sha256"])
        self.assertEqual(first["operation_counts"], {"4": 1, "5": 1, "6": 0, "7": 0})
        self.assertEqual(first["value_below_24"], 1)
        self.assertEqual(first["value_at_least_24"], 1)

if __name__ == "__main__":
    unittest.main()
