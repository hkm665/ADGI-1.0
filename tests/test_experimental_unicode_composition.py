import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Unicode composition research tests require PyTorch")

from adgi.natural_language_codec import RAW_UNICODE_BASE
from adgi.experimental_unicode_composition import InteractionAwareUnicodeEmbedding


class InteractionAwareUnicodeEmbeddingTests(unittest.TestCase):
    def _codes(self):
        return torch.tensor(
            [[RAW_UNICODE_BASE + ord("A"), RAW_UNICODE_BASE + ord("中")],
             [RAW_UNICODE_BASE + ord("🙂"), RAW_UNICODE_BASE + 0x10FFFF]],
            dtype=torch.long,
        )

    def test_preserves_batch_shape_and_additive_residual(self):
        torch.manual_seed(1729)
        model = InteractionAwareUnicodeEmbedding(d_model=12, interaction_rank=3)
        codes = self._codes()
        result = model(codes)
        self.assertEqual(tuple(result.shape), (2, 2, 12))
        scalar = codes - RAW_UNICODE_BASE
        high, middle, low = scalar >> 16, (scalar >> 8) & 0xFF, scalar & 0xFF
        additive = model.high_embedding(high) + model.middle_embedding(middle) + model.low_embedding(low)
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreater((result - additive).abs().max().item(), 0.0)

    def test_pairwise_and_joint_triple_paths_receive_gradients(self):
        torch.manual_seed(2718)
        model = InteractionAwareUnicodeEmbedding(d_model=8, interaction_rank=4)
        model(self._codes()).square().mean().backward()
        for parameter in (
            model.high_embedding.weight, model.middle_embedding.weight, model.low_embedding.weight,
            model.high_projection.weight, model.middle_projection.weight, model.low_projection.weight,
            model.pairwise_output.weight, model.triple_output.weight,
            model.pairwise_scale, model.triple_scale,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_parameter_matched_additive_control_keeps_identical_inventory(self):
        models = [InteractionAwareUnicodeEmbedding(16, 4, mode) for mode in InteractionAwareUnicodeEmbedding.MODES]
        counts = [sum(p.numel() for p in model.parameters()) for model in models]
        self.assertEqual(len(set(counts)), 1)
        additive = models[2]
        codes = self._codes()
        scalar = codes - RAW_UNICODE_BASE
        expected = (
            additive.high_embedding(scalar >> 16)
            + additive.middle_embedding((scalar >> 8) & 0xFF)
            + additive.low_embedding(scalar & 0xFF)
        )
        self.assertTrue(torch.equal(additive(codes), expected))

    def test_pairwise_only_disables_triple_contribution(self):
        torch.manual_seed(31415)
        full = InteractionAwareUnicodeEmbedding(8, 3, "full")
        pairwise = InteractionAwareUnicodeEmbedding(8, 3, "pairwise_only")
        pairwise.load_state_dict(full.state_dict())
        self.assertGreater((full(self._codes()) - pairwise(self._codes())).abs().max().item(), 0.0)

    def test_shuffled_control_breaks_aligned_field_composition(self):
        torch.manual_seed(42424)
        full = InteractionAwareUnicodeEmbedding(8, 3, "full")
        shuffled = InteractionAwareUnicodeEmbedding(8, 3, "shuffled_control")
        shuffled.load_state_dict(full.state_dict())
        codes = self._codes()
        torch.manual_seed(7)
        shuffled_result = shuffled(codes)
        torch.manual_seed(7)
        full_result = full(codes)
        self.assertGreater((shuffled_result - full_result).abs().max().item(), 0.0)

    def test_shuffle_never_moves_values_between_batch_examples(self):
        values = torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5, 1)
        torch.manual_seed(19)
        shuffled = InteractionAwareUnicodeEmbedding._shuffle_positions(values)
        for batch_index in range(values.shape[0]):
            self.assertTrue(torch.equal(
                torch.sort(values[batch_index, :, 0]).values,
                torch.sort(shuffled[batch_index, :, 0]).values,
            ))
        self.assertTrue(torch.equal(
            torch.sort(values.reshape(-1)).values,
            torch.sort(shuffled.reshape(-1)).values,
        ))

    def test_rejects_non_unicode_and_surrogate_codes(self):
        model = InteractionAwareUnicodeEmbedding(d_model=8, interaction_rank=2)
        for value in (RAW_UNICODE_BASE - 1, RAW_UNICODE_BASE + 0xD800, RAW_UNICODE_BASE + 0x110000):
            with self.assertRaises(ValueError):
                model(torch.tensor([value], dtype=torch.long))
        with self.assertRaises(TypeError):
            model(torch.tensor([RAW_UNICODE_BASE + 65], dtype=torch.float32))

    def test_parameter_growth_is_rank_bounded_not_unicode_cartesian(self):
        model = InteractionAwareUnicodeEmbedding(d_model=64, interaction_rank=8)
        count = sum(parameter.numel() for parameter in model.parameters())
        self.assertLess(count, 17 * 256 * 64)
        self.assertLess(count, 0x110000 * 64)


if __name__ == "__main__":
    unittest.main()
