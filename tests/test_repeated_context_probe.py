import unittest
from unittest.mock import SimpleNamespace
import torch
from scripts.probe_repeated_context import score_context

class RepeatedContextProbeTests(unittest.TestCase):
    def test_score_reports_probability_of_expected_cycle_token(self):
        class FakeModel:
            config = SimpleNamespace(max_seq_len=8)
            def __call__(self, input_ids, use_cache=False):
                logits = torch.tensor([[[0.0, 2.0, 1.0, -1.0]]])
                return {"logits": logits}
        result = score_context(FakeModel(), [1, 2, 3], 1)
        self.assertEqual(result["target_token_id"], 1)
        self.assertTrue(0.0 <= result["target_probability"] <= 1.0)
        self.assertEqual(result["top1_token_id"], 1)
        self.assertTrue(result["target_is_top1"])
        self.assertEqual(result["context_tokens"], 3)

    def test_context_is_bounded_to_model_window(self):
        class FakeModel:
            config = SimpleNamespace(max_seq_len=2)
            def __call__(self, input_ids, use_cache=False):
                self.asserted_length = input_ids.shape[1]
                return {"logits": torch.zeros((1, 2, 4))}
        model = FakeModel()
        score_context(model, [0, 1, 2, 3], 0)
        self.assertEqual(model.asserted_length, 2)

if __name__ == "__main__":
    unittest.main()
