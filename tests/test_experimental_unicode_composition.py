import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Unicode composition research tests require PyTorch")

from adgi.natural_language_codec import RAW_UNICODE_BASE
from adgi.experimental_unicode_composition import InteractionAwareUnicodeEmbedding


class InteractionAwareUnicodeEmbeddingTests(unittest.TestCase):
    def test_preserves_batch_shape_and_additive_residual(self):
        torch.manual_seed(1729)
        model = InteractionAwareUnicodeEmbedding(d_model=12, interaction_rank=3)
        codes = torch.tensor(
            [[RAW_UNICODE_BASE + ord("A"), RAW_UNICODE_BASE + ord("中")],
             [RAW_UNICODE_BASE + ord("🙂"), RAW_UNICODE_BASE + 0x10FFFF]],
            dtype=torch.long,
        )
        result = model(codes)
        self.assertEqual(tuple(result.shape), (2, 2, 12))
        scalar = codes - RAW_UNICODE_BASE
        high = scalar >> 16
        middle = (scalar >> 8) & 0xFF
        low = scalar & 0xFF
        additive = (
            model.high_embedding(high)
            + model.middle_embedding(middle)
            + model.low_embedding(low)
        )
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreater((result - additive).abs().max().item(), 0.0)

    def test_pairwise_and_joint_triple_paths_receive_gradients(self):
        torch.manual_seed(2718)
        model = InteractionAwareUnicodeEmbedding(d_model=8, interaction_rank=4)
        codes = torch.tensor(
            [RAW_UNICODE_BASE + ord("A"), RAW_UNICODE_BASE + ord("中"),
             RAW_UNICODE_BASE + ord("🙂"), RAW_UNICODE_BASE + 0x10FFFF],
            dtype=torch.long,
        )
        model(codes).square().mean().backward()
        for parameter in (
            model.high_embedding.weight,
            model.middle_embedding.weight,
            model.low_embedding.weight,
            model.high_projection.weight,
            model.middle_projection.weight,
            model.low_projection.weight,
            model.pairwise_output.weight,
            model.triple_output.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
        for parameter in (model.pairwise_scale, model.triple_scale):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(abs(parameter.grad.item()), 0.0)

    def test_rejects_non_unicode_and_surrogate_codes(self):
        model = InteractionAwareUnicodeEmbedding(d_model=8, interaction_rank=2)
        with self.assertRaises(ValueError):
            model(torch.tensor([RAW_UNICODE_BASE - 1], dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.tensor([RAW_UNICODE_BASE + 0xD800], dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.tensor([RAW_UNICODE_BASE + 0x110000], dtype=torch.long))
        with self.assertRaises(TypeError):
            model(torch.tensor([RAW_UNICODE_BASE + 65], dtype=torch.float32))

    def test_parameter_growth_is_rank_bounded_not_unicode_cartesian(self):
        model = InteractionAwareUnicodeEmbedding(d_model=64, interaction_rank=8)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        dense_unicode_table = 0x110000 * 64
        pair_table = 17 * 256 * 64
        self.assertLess(parameter_count, pair_table)
        self.assertLess(parameter_count, dense_unicode_table)


if __name__ == "__main__":
    unittest.main()
