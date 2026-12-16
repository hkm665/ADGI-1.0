import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_sequence_compression import FixedBlockSequenceCompressor


@unittest.skipIf(torch is None, "PyTorch is required")
class FixedBlockSequenceCompressorTests(unittest.TestCase):
    def test_ratio_one_is_exact_identity_and_maps_each_token(self):
        module = FixedBlockSequenceCompressor(d_model=8, compression_factor=1)
        values = torch.randn(2, 5, 8)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]])
        result = module(values, attention_mask=mask)
        expected = values * mask.bool().unsqueeze(-1)
        self.assertTrue(torch.equal(result["compressed_embeddings"], expected))
        self.assertTrue(torch.equal(result["slot_mask"], mask.bool()))
        self.assertEqual(result["token_to_slot"].tolist(), [
            [0, 1, 2, 3, 4], [0, 1, -1, -1, -1]
        ])

    def test_partial_final_block_and_source_byte_spans(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        values = torch.randn(1, 5, 4)
        offsets = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4], [4, 6]]])
        result = module(values, token_byte_offsets=offsets)
        self.assertEqual(result["compressed_embeddings"].shape, (1, 3, 4))
        self.assertEqual(result["slot_token_counts"].tolist(), [[2, 2, 1]])
        self.assertEqual(result["slot_byte_spans"].tolist(), [[[0, 2], [2, 4], [4, 6]]])
        self.assertEqual(result["token_to_slot"].tolist(), [[0, 0, 1, 1, 2]])
        # Token ranges are sequence-global (batch-independent), unlike per-example
        # byte spans and token_to_slot mappings.
        self.assertEqual(result["slot_source_token_ranges"].shape, (3, 2))
        self.assertEqual(result["slot_source_token_ranges"].tolist(), [[0, 2], [2, 4], [4, 5]])
        self.assertEqual(
            result["causal_contract"],
            "slot_is_safe_only_for_targets_after_its_source_block",
        )

    def test_padding_is_invariant_and_padding_only_slots_are_zero(self):
        module = FixedBlockSequenceCompressor(d_model=8, compression_factor=2)
        values = torch.randn(2, 5, 8)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        first = module(values, attention_mask=mask)
        changed = values.clone()
        changed[0, 3:] = torch.randn_like(changed[0, 3:]) * 100
        second = module(changed, attention_mask=mask)
        self.assertTrue(torch.allclose(
            first["compressed_embeddings"][0], second["compressed_embeddings"][0]
        ))
        self.assertTrue(torch.equal(
            first["compressed_embeddings"][0, 2:], torch.zeros_like(
                first["compressed_embeddings"][0, 2:]
            )
        ))
        self.assertEqual(first["slot_mask"].tolist(), [[True, True, False], [True, True, True]])

    def test_left_padding_and_interior_mask_holes_are_rejected(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        values = torch.randn(1, 4, 4)
        with self.assertRaisesRegex(ValueError, "right-padded contiguous prefixes"):
            module(values, attention_mask=torch.tensor([[0, 1, 1, 1]]))
        with self.assertRaisesRegex(ValueError, "right-padded contiguous prefixes"):
            module(values, attention_mask=torch.tensor([[1, 0, 1, 0]]))

    def test_right_padding_preserves_valid_block_boundaries(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        values = torch.randn(1, 3, 4)
        short = module(values, attention_mask=torch.tensor([[1, 1, 1]]))
        padded_values = torch.cat((values, torch.randn(1, 3, 4) * 100), dim=1)
        padded = module(
            padded_values,
            attention_mask=torch.tensor([[1, 1, 1, 0, 0, 0]]),
        )
        self.assertTrue(torch.allclose(
            short["compressed_embeddings"][0],
            padded["compressed_embeddings"][0, :short["compressed_embeddings"].shape[1]],
        ))
        self.assertEqual(padded["token_to_slot"].tolist(), [[0, 0, 1, -1, -1, -1]])

    def test_every_valid_source_position_has_a_gradient_path(self):
        torch.manual_seed(19)
        module = FixedBlockSequenceCompressor(d_model=8, compression_factor=4)
        values = torch.randn(2, 9, 8, requires_grad=True)
        mask = torch.tensor([[1] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0]])
        result = module(values, attention_mask=mask)
        weights = torch.randn_like(result["compressed_embeddings"])
        (result["compressed_embeddings"] * weights).sum().backward()
        norms = values.grad.abs().sum(dim=-1)
        self.assertTrue(torch.all(norms[mask.bool()] > 0).item())
        self.assertTrue(torch.all(norms[~mask.bool()] == 0).item())

    def test_invalid_masks_and_spans_fail_closed(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        values = torch.randn(1, 3, 4)
        with self.assertRaisesRegex(ValueError, "zero/one"):
            module(values, attention_mask=torch.tensor([[1, 2, 1]]))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            module(values, token_byte_offsets=torch.tensor([[[0, 1], [2, 2], [2, 3]]]))

    def test_byte_spans_are_monotonic_non_overlapping_and_within_source(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        values = torch.randn(1, 3, 4)
        offsets = torch.tensor([[[0, 1], [1, 3], [3, 4]]])
        result = module(values, token_byte_offsets=offsets, source_byte_length=4)
        self.assertEqual(result["source_byte_length"], 4)
        with self.assertRaisesRegex(ValueError, "monotonic and non-overlapping"):
            module(
                values,
                token_byte_offsets=torch.tensor([[[0, 2], [1, 3], [3, 4]]]),
            )
        with self.assertRaisesRegex(ValueError, "exceed source_byte_length"):
            module(
                values,
                token_byte_offsets=torch.tensor([[[0, 1], [1, 3], [3, 5]]]),
                source_byte_length=4,
            )

    def test_invalid_epsilon_is_rejected(self):
        for eps in (True, False, 0, -1.0, float("inf"), float("nan"), "1e-6"):
            with self.subTest(eps=eps):
                with self.assertRaisesRegex(ValueError, "eps"):
                    FixedBlockSequenceCompressor(d_model=4, compression_factor=2, eps=eps)

    def test_empty_rows_are_rejected_for_single_and_multiple_tokens(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        for sequence in (1, 3):
            with self.subTest(sequence=sequence):
                values = torch.randn(1, sequence, 4)
                mask = torch.zeros(1, sequence, dtype=torch.long)
                with self.assertRaisesRegex(ValueError, "at least one valid source token"):
                    module(values, attention_mask=mask)

    def test_mixed_batch_rejects_an_empty_sample_row(self):
        module = FixedBlockSequenceCompressor(d_model=4, compression_factor=2)
        values = torch.randn(2, 3, 4)
        mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "at least one valid source token"):
            module(values, attention_mask=mask)


if __name__ == "__main__":
    unittest.main()
