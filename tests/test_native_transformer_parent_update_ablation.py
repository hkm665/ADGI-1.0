import unittest

import torch

from scripts.native_transformer_parent_update_ablation import batch_summary


class ParentUpdateAblationTests(unittest.TestCase):
    def test_batch_summary_records_operation_and_value_composition(self):
        batch = {
            "input_ids": torch.tensor([
                [4, 16, 17],
                [5, 25, 27],
                [6, 23, 22],
                [7, 31, 29],
                [4, 20, 21],
            ]),
            "labels": torch.tensor([
                [-100, -100, 17],
                [-100, -100, 27],
                [-100, -100, 22],
                [-100, -100, 29],
                [-100, -100, 21],
            ]),
        }
        summary = batch_summary(batch, 254)
        self.assertEqual(summary["update"], 254)
        self.assertEqual(summary["batch_size"], 5)
        self.assertEqual(summary["operation_counts"], {"4": 2, "5": 1, "6": 1, "7": 1})
        self.assertEqual(summary["value_below_24"], 3)
        self.assertEqual(summary["value_at_least_24"], 2)
        self.assertEqual(summary["unique_rows"], 5)
        self.assertEqual(len(summary["batch_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
