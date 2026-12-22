import unittest

import torch

from scripts.native_transformer_parent_readiness_diagnostics import capture_per_example


class FixedLogitModel(torch.nn.Module):
    def forward(self, input_ids, labels):
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, 8)
        logits[:, 1, 3] = 2.0
        logits[:, 1, 4] = 1.0
        return {"logits": logits, "loss": torch.tensor(0.5)}


class ParentReadinessDiagnosticsTests(unittest.TestCase):
    def test_per_example_capture_uses_causal_shift_and_target_margin(self):
        model = FixedLogitModel()
        batch = {
            "input_ids": torch.tensor([[4, 16, 3], [5, 17, 4]]),
            "labels": torch.tensor([[-100, -100, 3], [-100, -100, 4]]),
        }
        result = capture_per_example(model, batch)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(len(result["examples"]), 2)
        self.assertEqual(result["examples"][0]["predicted"], 3)
        self.assertTrue(result["examples"][0]["correct"])
        self.assertEqual(result["examples"][1]["predicted"], 3)
        self.assertFalse(result["examples"][1]["correct"])
        self.assertAlmostEqual(
            result["examples"][0]["top1_minus_target_logit"], 0.0
        )
        self.assertGreater(
            result["examples"][1]["top1_minus_target_logit"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
