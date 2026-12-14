import unittest

import torch

from scripts.context_uncertainty_experiment import (
    candidate_mask, soft_target_loss, apply_evidence, TARGETS,
)


class ContextUncertaintyTests(unittest.TestCase):
    def test_candidate_support_matches_information_available(self):
        content = torch.tensor([0, 1, 0, 1])
        channel = torch.tensor([0, 0, 1, 1])
        self.assertEqual(candidate_mask(content, channel, "complete").sum(1).tolist(), [1] * 4)
        self.assertEqual(candidate_mask(content, channel, "content_missing").sum(1).tolist(), [2] * 4)
        self.assertEqual(candidate_mask(content, channel, "channel_missing").sum(1).tolist(), [2] * 4)
        both = candidate_mask(content, channel, "both_missing")
        self.assertEqual(both.sum(1).tolist(), [4] * 4)
        self.assertTrue(all(both[i, list(TARGETS)].all() for i in range(4)))

    def test_missing_factor_removes_only_that_factor(self):
        tokens = torch.tensor([[40], [41]])
        types = torch.tensor([[0], [3]])
        content = torch.tensor([0, 1])
        channel = torch.tensor([0, 1])
        t, h = apply_evidence(tokens, types, content, channel, "content_missing")
        self.assertEqual(t[:, 0].tolist(), [43, 43])
        self.assertEqual(h, types)
        t, h = apply_evidence(tokens, types, content, channel, "channel_missing")
        self.assertEqual(t, tokens)
        self.assertEqual(h[:, 0].tolist(), [5, 5])

    def test_soft_target_loss_is_finite_and_differentiable(self):
        logits = torch.randn(4, 64, requires_grad=True)
        support = candidate_mask(torch.tensor([0, 0, 1, 1]),
                                 torch.tensor([0, 1, 0, 1]), "both_missing")
        loss = soft_target_loss(logits, support)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
