import unittest

import torch

from adgi.full_context_compute import FullContextComputer
from adgi.native_transformer import NativeTransformerConfig, build_model


class FullContextComputeTests(unittest.TestCase):
    def _model(self):
        config = NativeTransformerConfig(
            vocab_size=64,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=8,
            enable_lcsi=True,
        )
        return build_model(config)

    def test_every_chunk_is_encoded_and_globally_fused(self):
        torch.manual_seed(7)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        computer.eval()
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
        with torch.no_grad():
            first = computer(ids)
            changed = ids.clone()
            changed[0, -1] = 31
            second = computer(changed)
        self.assertEqual(first["processed_tokens"].tolist(), [16])
        self.assertEqual(first["processed_chunks"].tolist(), [2])
        self.assertEqual(first["chunk_states"].shape, (1, 2, 32))
        self.assertEqual(first["cognitive_state_vectors"].shape, (1, 4, 32))
        self.assertFalse(torch.allclose(first["cognitive_state_vectors"], second["cognitive_state_vectors"]))

    def test_all_chunks_have_gradient_paths_into_shared_transformer(self):
        torch.manual_seed(11)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
        result = computer(ids)
        result["cognitive_state_vectors"].square().mean().backward()
        grad = model.token_embedding.weight.grad
        self.assertIsNotNone(grad)
        for token_id in ids[0].tolist():
            self.assertGreater(float(grad[token_id].abs().sum()), 0.0)

    def test_latents_condition_normal_model_forward_through_lcsi(self):
        torch.manual_seed(13)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        context = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
        target = torch.tensor([[20, 21, 22]])
        encoded = computer(context)
        output = model(
            target,
            cognitive_state_vectors=encoded["cognitive_state_vectors"],
            cognitive_state_mask=encoded["cognitive_state_mask"],
            cognitive_state_mode="cross_attention",
        )
        self.assertEqual(output["logits"].shape, (1, 3, 64))

    def test_rejects_model_without_lcsi_and_empty_rows(self):
        base = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1,
            d_ff=32, max_seq_len=8,
        ))
        with self.assertRaisesRegex(ValueError, "enable_lcsi"):
            FullContextComputer(base, chunk_size=8)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8)
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            computer(torch.tensor([[4, 5]]), attention_mask=torch.zeros((1, 2), dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
