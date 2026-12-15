import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model

from scripts.context_uncertainty_experiment import (
    candidate_mask, soft_target_loss, apply_evidence, TARGETS,
    MASK_CONTENT_TOKEN, MASK_CHANNEL_TYPE, MODEL_VOCAB_SIZE, MODEL_CONTEXT_TYPES,
    build_training_evidence,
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
        self.assertEqual(t[:, 0].tolist(), [MASK_CONTENT_TOKEN, MASK_CONTENT_TOKEN])
        self.assertTrue(torch.equal(h, types))
        t, h = apply_evidence(tokens, types, content, channel, "channel_missing")
        self.assertTrue(torch.equal(t, tokens))
        self.assertEqual(h[:, 0].tolist(), [MASK_CHANNEL_TYPE, MASK_CHANNEL_TYPE])

    def test_missing_markers_are_outside_real_token_and_channel_ranges(self):
        self.assertEqual(MODEL_VOCAB_SIZE, 66)
        self.assertEqual(MODEL_CONTEXT_TYPES, 7)
        self.assertGreaterEqual(MASK_CONTENT_TOKEN, 64)
        self.assertNotIn(MASK_CONTENT_TOKEN, [1, 2, 10, 20, 21, 22, 23, 40, 41])
        self.assertGreaterEqual(MASK_CHANNEL_TYPE, 6)
        self.assertNotIn(MASK_CHANNEL_TYPE, range(6))

    def test_native_transformer_accepts_dedicated_missing_markers(self):
        config = NativeTransformerConfig(
            vocab_size=MODEL_VOCAB_SIZE,
            context_types=MODEL_CONTEXT_TYPES,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=8,
        )
        model = build_model(config)
        output = model(
            torch.tensor([[1, 10, 2]]),
            context_input_ids=torch.tensor([[MASK_CONTENT_TOKEN]]),
            context_type_ids=torch.tensor([[MASK_CHANNEL_TYPE]]),
        )
        self.assertEqual(tuple(output["logits"].shape), (1, 4, MODEL_VOCAB_SIZE))

    def test_training_batch_builds_all_missing_evidence_levels(self):
        tokens = torch.tensor([[40], [41], [40], [41]])
        types = torch.tensor([[0], [0], [3], [3]])
        content = torch.tensor([0, 1, 0, 1])
        channel = torch.tensor([0, 0, 1, 1])
        modes = torch.tensor([0, 1, 2, 3])
        input_tokens, input_types, support = build_training_evidence(
            tokens, types, content, channel, modes
        )
        self.assertEqual(input_tokens[:, 0].tolist(), [40, MASK_CONTENT_TOKEN, 40, MASK_CONTENT_TOKEN])
        self.assertEqual(input_types[:, 0].tolist(), [0, 0, MASK_CHANNEL_TYPE, MASK_CHANNEL_TYPE])
        self.assertEqual(support.shape, (4, MODEL_VOCAB_SIZE))
        self.assertEqual(support.sum(1).tolist(), [1, 2, 2, 4])

    def test_soft_target_loss_is_finite_and_differentiable(self):
        logits = torch.randn(4, MODEL_VOCAB_SIZE, requires_grad=True)
        support = candidate_mask(torch.tensor([0, 0, 1, 1]),
                                 torch.tensor([0, 1, 0, 1]), "both_missing")
        loss = soft_target_loss(logits, support)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
