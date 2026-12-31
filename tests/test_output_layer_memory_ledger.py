import unittest

from scripts.estimate_output_layer_memory import build_ledger


class OutputLayerMemoryLedgerTests(unittest.TestCase):
    def test_direct_bf16_counts_full_accumulator_and_streaming_tile(self):
        result = build_ledger(
            vocab=16, d_model=8, positions=4, position_chunk=2, vocab_tile=3,
            parameter_dtype="bf16", activation_dtype="bf16",
            gradient_dtype="bf16", accumulator_dtype="fp32",
            optimizer_state_dtype="bf16", include_adamw=True,
            optimizer_tile_size=24,
        )
        parts = result["components_bytes"]
        self.assertEqual(parts["output_weight"], 16 * 8 * 2)
        self.assertEqual(parts["output_weight_gradient"], 16 * 8 * 2)
        self.assertEqual(parts["adamw_first_and_second_moments"], 2 * 16 * 8 * 2)
        self.assertEqual(parts["tiled_adamw_denominator_temporary"], 24 * 2)
        self.assertEqual(result["output_parameter_gradient_adamw_bytes"], 16 * 8 * 8)
        self.assertEqual(parts["position_chunk_full_weight_grad_accumulator"], 16 * 8 * 4)
        self.assertEqual(parts["streaming_fp32_or_fp64_weight_grad_tile"], 3 * 8 * 4)
        self.assertEqual(parts["position_chunk_logits_upper_bound"], 2 * 16 * 2)
        self.assertEqual(parts["streaming_tile_logits_upper_bound"], 2 * 3 * 2)
        self.assertEqual(parts["streaming_backward_logits_and_probabilities"], 2 * 2 * 3 * 4)
        self.assertEqual(parts["streaming_backward_low_precision_projection_tile"], 2 * 3 * 2)

    def test_fp32_master_gradient_and_accumulator_are_same_size(self):
        result = build_ledger(
            vocab=10, d_model=4, positions=3, position_chunk=2, vocab_tile=4,
            parameter_dtype="fp32", activation_dtype="bf16",
            gradient_dtype="fp32", accumulator_dtype="fp32",
            optimizer_state_dtype="fp32", include_adamw=True,
        )
        parts = result["components_bytes"]
        self.assertEqual(parts["output_weight"], 10 * 4 * 4)
        self.assertEqual(parts["output_weight_gradient"], 10 * 4 * 4)
        self.assertEqual(parts["position_chunk_full_weight_grad_accumulator"],
                         parts["output_weight_gradient"])
        self.assertEqual(result["output_parameter_gradient_adamw_bytes"], 10 * 4 * 16)
        self.assertEqual(parts["streaming_backward_logits_and_probabilities"], 2 * 2 * 4 * 4)
        self.assertEqual(parts["streaming_backward_low_precision_projection_tile"], 2 * 4 * 2)

    def test_chunk_sizes_are_clamped_to_actual_dimensions(self):
        result = build_ledger(
            vocab=5, d_model=3, positions=2, position_chunk=99, vocab_tile=99,
            parameter_dtype="fp32", activation_dtype="fp32",
            gradient_dtype="fp32", accumulator_dtype="fp32",
            optimizer_state_dtype="fp32", include_adamw=False,
        )
        self.assertEqual(result["dimensions"]["position_chunk"], 2)
        self.assertEqual(result["dimensions"]["vocab_tile"], 5)
        self.assertEqual(result["components_bytes"]["adamw_first_and_second_moments"], 0)

    def test_invalid_dimensions_and_dtypes_are_rejected(self):
        base = dict(
            vocab=5, d_model=3, positions=2, position_chunk=1, vocab_tile=2,
            parameter_dtype="fp32", activation_dtype="fp32",
            gradient_dtype="fp32", accumulator_dtype="fp32",
            optimizer_state_dtype="fp32", include_adamw=True,
        )
        with self.assertRaisesRegex(ValueError, "positive"):
            build_ledger(**{**base, "vocab": 0})
        with self.assertRaisesRegex(ValueError, "unsupported"):
            build_ledger(**{**base, "parameter_dtype": "int8"})


if __name__ == "__main__":
    unittest.main()
