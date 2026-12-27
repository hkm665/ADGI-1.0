import unittest

from scripts.probe_repetition_logits import _distribution_metrics


class RepetitionLogitProbeTests(unittest.TestCase):
    def test_distribution_metrics_are_finite_and_include_eos(self):
        import torch

        logits = torch.tensor([0.0, 1.0, -1.0, 0.5])
        result = _distribution_metrics(logits, 1)
        self.assertEqual(result["top1_token_id"], 1)
        self.assertGreaterEqual(result["eos_probability"], 0.0)
        self.assertLessEqual(result["eos_probability"], 1.0)
        self.assertGreater(result["entropy_nats"], 0.0)
        self.assertEqual(result["chosen_token_id"], 1)

    def test_distribution_metrics_reject_no_shape_by_contract(self):
        import torch

        with self.assertRaises((IndexError, RuntimeError)):
            _distribution_metrics(torch.tensor(1.0), 0)


if __name__ == "__main__":
    unittest.main()
