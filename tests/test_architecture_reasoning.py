import unittest

from adgi.architecture_reasoning import infer_transformer_architecture, propose_architecture_candidates


class ArchitectureReasoningTests(unittest.TestCase):
    def test_infers_observable_native_transformer_structure(self):
        config = {"d_model": 32, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
                  "d_ff": 64, "vocab_size": 260, "rope_theta": 10000.0}
        shapes = {
            "token_embedding.weight": (260, 32),
            "layers.0.attention.q_proj.weight": (32, 32),
            "layers.0.attention.k_proj.weight": (16, 32),
            "layers.0.feed_forward.gate_proj.weight": (64, 32),
            "layers.0.feed_forward.up_proj.weight": (64, 32),
            "layers.0.feed_forward.down_proj.weight": (32, 64),
            "layers.1.attention.q_proj.weight": (32, 32),
            "layers.1.attention.k_proj.weight": (16, 32),
            "layers.1.attention.rope.inv_freq": (4,),
            "layers.1.attn_norm.weight": (32,),
        }
        result = infer_transformer_architecture(config, shapes)
        self.assertEqual(result.inferred["d_model"], 32)
        self.assertEqual(result.inferred["observed_layer_count"], 2)
        self.assertEqual(result.inferred["query_to_kv_projection_ratio"], 2)
        self.assertEqual(result.inferred["feed_forward_family"], "gated_mlp_candidate")
        self.assertEqual(result.inferred["positional_encoding"], "rotary_embedding")

    def test_does_not_overclaim_from_incomplete_weights(self):
        result = infer_transformer_architecture({}, {"linear.weight": (32, 32)})
        self.assertEqual(result.confidence, "low_to_moderate_from_tensor_shapes")
        self.assertTrue(result.unknowns)
        self.assertIn("not uniquely", " ".join(result.limitations))

    def test_candidate_search_respects_constraints_and_budget(self):
        rows = propose_architecture_candidates(vocab_size=260, parameter_budget=2_000_000,
            widths=(32, 64), depths=(1, 2), head_counts=(2, 4), kv_head_counts=(1, 2))
        self.assertTrue(rows)
        self.assertTrue(all(x["estimated_parameters"] <= 2_000_000 for x in rows))
        self.assertTrue(all(x["n_heads"] % x["n_kv_heads"] == 0 for x in rows))
        self.assertTrue(all((x["d_model"] // x["n_heads"]) % 2 == 0 for x in rows))

    def test_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            propose_architecture_candidates(vocab_size=260, parameter_budget=0)


if __name__ == "__main__":
    unittest.main()
