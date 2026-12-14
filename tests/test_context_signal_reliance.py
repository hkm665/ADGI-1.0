import unittest

import torch

from scripts import context_conditioning_experiment as conditioning
from scripts.context_signal_reliance_experiment import corrupt_context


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
