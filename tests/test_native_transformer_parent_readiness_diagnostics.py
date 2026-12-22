import unittest
from unittest import mock

import torch

from scripts.native_transformer_parent_readiness_diagnostics import (
    capture_per_example,
    evaluate_training_checkpoint,
)


class FixedLogitModel(torch.nn.Module):
    def forward(self, input_ids, labels):
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, 8)
        logits[:, 1, 3] = 2.0
        logits[:, 1, 4] = 1.0
        return {"logits": logits, "loss": torch.tensor(0.5)}


class ParentReadinessDiagnosticsTests(unittest.TestCase):
    def test_training_replay_preserves_parent_pilot_evaluation_cadence(self):
        model = FixedLogitModel()
        batch = {
            "input_ids": torch.tensor([[4, 16, 3]]),
            "labels": torch.tensor([[-100, -100, 3]]),
        }
        with mock.patch(
            "scripts.native_transformer_parent_readiness_diagnostics.evaluate_parent",
            return_value={"loss": 0.5, "accuracy": 1.0},
        ) as evaluate_parent_mock:
            result = evaluate_training_checkpoint(model, batch, 16, (208, 224, *range(240, 257)))
        self.assertEqual(result, {"loss": 0.5, "accuracy": 1.0})
        evaluate_parent_mock.assert_called_once_with(model, batch)

    def test_snapshot_updates_use_detailed_capture(self):
        model = FixedLogitModel()
        batch = {
            "input_ids": torch.tensor([[4, 16, 3]]),
            "labels": torch.tensor([[-100, -100, 3]]),
        }
        with mock.patch(
            "scripts.native_transformer_parent_readiness_diagnostics.capture_per_example",
            return_value={"accuracy": 1.0},
        ) as capture_mock:
            result = evaluate_training_checkpoint(model, batch, 240, (208, 224, *range(240, 257)))
        self.assertEqual(result, {"accuracy": 1.0})
        capture_mock.assert_called_once_with(model, batch)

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
