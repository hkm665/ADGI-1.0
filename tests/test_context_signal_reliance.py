import unittest

import torch

from scripts import context_conditioning_experiment as conditioning
from scripts.context_signal_reliance_experiment import CONDITIONS, corrupt_context


class ContextSignalRelianceTests(unittest.TestCase):
    def test_symmetric_full_rate_flips_both_signals(self):
        tokens = torch.tensor([[conditioning.TOKEN_A], [conditioning.TOKEN_B]])
        types = torch.tensor([[conditioning.CHANNEL_A], [conditioning.CHANNEL_B]])
        generator = torch.Generator().manual_seed(7)
        spec = {
            "content_rate": 1.0,
            "channel_rate": 1.0,
            "content_corruption": "flip",
        }
        changed_tokens, changed_types = corrupt_context(tokens, types, generator, spec)
        self.assertTrue(torch.equal(
            changed_tokens,
            torch.tensor([[conditioning.TOKEN_B], [conditioning.TOKEN_A]]),
        ))
        self.assertTrue(torch.equal(
            changed_types,
            torch.tensor([[conditioning.CHANNEL_B], [conditioning.CHANNEL_A]]),
        ))

    def test_zero_rate_preserves_both_signals(self):
        tokens = torch.tensor([[conditioning.TOKEN_A], [conditioning.TOKEN_B]])
        types = torch.tensor([[conditioning.CHANNEL_A], [conditioning.CHANNEL_B]])
        generator = torch.Generator().manual_seed(11)
        spec = {
            "content_rate": 0.0,
            "channel_rate": 0.0,
            "content_corruption": "erase",
        }
        changed_tokens, changed_types = corrupt_context(tokens, types, generator, spec)
        self.assertTrue(torch.equal(changed_tokens, tokens))
        self.assertTrue(torch.equal(changed_types, types))

    def test_asymmetric_error_conditions_use_matched_flip_semantics(self):
        channel_advantage = CONDITIONS["content_flip_30_channel_flip_10"]
        content_advantage = CONDITIONS["content_flip_10_channel_flip_30"]
        self.assertEqual(channel_advantage["content_corruption"], "flip")
        self.assertEqual(content_advantage["content_corruption"], "flip")
        self.assertEqual(
            (channel_advantage["content_rate"], channel_advantage["channel_rate"]),
            (0.30, 0.10),
        )
        self.assertEqual(
            (content_advantage["content_rate"], content_advantage["channel_rate"]),
            (0.10, 0.30),
        )

    def test_missingness_conditions_are_not_labeled_as_false_signal_rates(self):
        missing_content = CONDITIONS["content_missing_30_channel_flip_10"]
        self.assertEqual(missing_content["content_corruption"], "erase")
        self.assertEqual(missing_content["content_rate"], 0.30)

    def test_unknown_content_corruption_is_rejected(self):
        tokens = torch.tensor([[conditioning.TOKEN_A]])
        types = torch.tensor([[conditioning.CHANNEL_A]])
        spec = {
            "content_rate": 1.0,
            "channel_rate": 0.0,
            "content_corruption": "unknown",
        }
        with self.assertRaisesRegex(ValueError, "unknown content corruption"):
            corrupt_context(tokens, types, torch.Generator().manual_seed(1), spec)


if __name__ == "__main__":
    unittest.main()
