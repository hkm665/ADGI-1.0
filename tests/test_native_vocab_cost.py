import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import NativeTransformerConfig, build_model, count_parameters
from scripts.analyze_native_vocab_cost import estimate_cost


class NativeVocabularyCostTests(unittest.TestCase):
    def test_estimate_matches_real_default_dense_model_with_tied_embeddings(self):
        config = NativeTransformerConfig(
            vocab_size=1024, d_model=128, n_layers=12, n_heads=4,
            n_kv_heads=2, d_ff=352, tie_embeddings=True,
        )
        estimate = estimate_cost(
            vocab_size=config.vocab_size, d_model=config.d_model,
            n_layers=config.n_layers, n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads, d_ff=config.d_ff,
            context_types=config.context_types, tie_embeddings=config.tie_embeddings,
        )
        if torch is not None:
            model = build_model(config)
            self.assertEqual(estimate["total_unique_parameters"], count_parameters(model))
        self.assertEqual(estimate["embedding_matrix_parameters"], 1024 * 128)
        self.assertEqual(estimate["unique_output_matrix_parameters"], 0)

    def test_untied_output_matrix_adds_one_full_vocabulary_matrix(self):
        tied = estimate_cost(vocab_size=4096, tie_embeddings=True)
        untied = estimate_cost(vocab_size=4096, tie_embeddings=False)
        self.assertEqual(
            untied["total_unique_parameters"] - tied["total_unique_parameters"],
            4096 * 128,
        )
        self.assertEqual(untied["unique_output_matrix_parameters"], 4096 * 128)

    def test_default_baseline_capacity_costs(self):
        expected = {
            32768: (6410112, 4194304),
            65536: (10604416, 8388608),
            131072: (18993024, 16777216),
        }
        for vocab_size, (total, embedding) in expected.items():
            with self.subTest(vocab_size=vocab_size):
                result = estimate_cost(vocab_size=vocab_size)
                self.assertEqual(result["total_unique_parameters"], total)
                self.assertEqual(result["embedding_matrix_parameters"], embedding)

    def test_invalid_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            estimate_cost(vocab_size=1024, d_model=127)
        with self.assertRaises(ValueError):
            estimate_cost(vocab_size=3)
        with self.assertRaises(ValueError):
            estimate_cost(vocab_size=1024, n_heads=4, n_kv_heads=3)


if __name__ == "__main__":
    unittest.main()
