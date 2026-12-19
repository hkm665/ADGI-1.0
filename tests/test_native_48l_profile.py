import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch is required")
class Canonical48LayerProfileTests(unittest.TestCase):
    def test_profile_declares_48_layers_and_bounded_context_contract(self):
        config = NativeTransformerConfig.adgi_48l_profile()
        self.assertEqual(config.n_layers, 48)
        self.assertEqual(config.max_seq_len, 4096)
        self.assertEqual(config.max_position_embeddings, 1_000_000)
        self.assertEqual(config.ffn_type, "swiglu")

    def test_profile_builds_48_real_transformer_blocks(self):
        config = NativeTransformerConfig.adgi_48l_profile(
            vocab_size=260,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=8,
            dropout=0.0,
        )
        model = build_model(config)
        self.assertEqual(len(model.layers), 48)
        self.assertEqual(model.config.n_layers, 48)

    def test_forward_backward_reaches_every_one_of_48_layers(self):
        torch.manual_seed(48048)
        config = NativeTransformerConfig.adgi_48l_profile(
            vocab_size=260,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=8,
            dropout=0.0,
        )
        model = build_model(config)
        tokens = torch.tensor([[1, 21, 22, 23, 24, 25]])
        result = model(tokens, labels=tokens)
        self.assertTrue(torch.isfinite(result["loss"]).item())
        result["loss"].backward()
        layer_gradient_counts = []
        for layer in model.layers:
            grads = [p.grad for p in layer.parameters() if p.requires_grad]
            self.assertTrue(grads)
            self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads))
            layer_gradient_counts.append(sum(float(g.abs().sum()) for g in grads))
        self.assertEqual(len(layer_gradient_counts), 48)
        self.assertTrue(all(value > 0.0 for value in layer_gradient_counts))


if __name__ == "__main__":
    unittest.main()
