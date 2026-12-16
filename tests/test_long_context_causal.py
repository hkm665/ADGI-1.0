import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.long_context_causal import LongContextCausalTrainer


def tiny_model(*, layers=2, seed=13):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=32,
        d_model=16,
        n_layers=layers,
        n_heads=4,
        n_kv_heads=2,
        d_ff=32,
        max_seq_len=16,
        max_position_embeddings=128,
        enable_lcsi=True,
    )
    model = build_model(config)
    for layer in model.layers:
        layer.cognitive_state_cross_gate.data.fill_(0.35)
    return model


class LongContextCausalTrainerTests(unittest.TestCase):
    def test_single_chunk_logits_and_loss_match_native_causal_forward(self):
        model = tiny_model()
        trainer = LongContextCausalTrainer(
            model, chunk_size=16, memory_slots=2, gradient_checkpointing=False
        )
        model.eval()
        trainer.eval()
        ids = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.long)

        result = trainer(ids, return_chunk_logits=True)
        reference = model(
            ids[:, :-1],
            position_ids=torch.arange(ids.shape[1] - 1),
            return_hidden_states=True,
            compute_logits=True,
        )
        expected = torch.nn.functional.cross_entropy(
            reference["logits"].reshape(-1, reference["logits"].shape[-1]),
            ids[:, 1:].reshape(-1),
        )
        self.assertTrue(torch.allclose(result["chunk_logits"][0], reference["logits"], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(result["language_model_loss"], expected, atol=1e-6, rtol=1e-6))
        self.assertEqual(result["target_count"], ids.shape[1] - 1)

    def test_chunk_boundary_targets_are_owned_exactly_once(self):
        model = tiny_model()
        trainer = LongContextCausalTrainer(
            model, chunk_size=3, memory_slots=2, gradient_checkpointing=False
        )
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        result = trainer(ids)
        self.assertEqual(result["chunk_target_ranges"], [(0, 3), (3, 6), (6, 7)])
        self.assertEqual(result["target_count"], 7)
        self.assertTrue(torch.equal(
            result["target_coverage"],
            torch.ones(7, dtype=torch.int16),
        ))

    def test_future_chunk_tokens_cannot_change_earlier_chunk_logits(self):
        model = tiny_model()
        trainer = LongContextCausalTrainer(
            model, chunk_size=3, memory_slots=2, gradient_checkpointing=False
        )
        trainer.eval()
        first = torch.tensor([[4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        changed_future = torch.tensor([[4, 5, 6, 19, 18, 17, 16]], dtype=torch.long)
        left = trainer(first, return_chunk_logits=True)
        right = trainer(changed_future, return_chunk_logits=True)
        self.assertTrue(torch.allclose(
            left["chunk_logits"][0], right["chunk_logits"][0], atol=0.0, rtol=0.0
        ))

    def test_prior_chunk_changes_can_influence_later_chunk_through_memory(self):
        model = tiny_model()
        trainer = LongContextCausalTrainer(
            model, chunk_size=3, memory_slots=2, gradient_checkpointing=False
        )
        trainer.eval()
        original = torch.tensor([[4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        changed_past = torch.tensor([[11, 12, 13, 7, 8, 9, 10]], dtype=torch.long)
        left = trainer(original, return_chunk_logits=True)
        right = trainer(changed_past, return_chunk_logits=True)
        self.assertFalse(torch.allclose(
            left["chunk_logits"][1], right["chunk_logits"][1], atol=1e-7, rtol=1e-7
        ))

    def test_backward_reaches_all_48_layers_and_memory_reducer(self):
        model = tiny_model(layers=48, seed=19)
        trainer = LongContextCausalTrainer(
            model, chunk_size=2, memory_slots=2, gradient_checkpointing=False
        )
        ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long)
        output = trainer(ids)
        output["loss"].backward()
        for index, layer in enumerate(model.layers):
            grads = [p.grad for p in layer.parameters() if p.requires_grad]
            self.assertTrue(any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads),
                            msg=f"layer {index} did not receive finite non-zero gradient")
        reducer_grads = [p.grad for p in trainer.memory_reducer.parameters()]
        self.assertTrue(any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in reducer_grads))

    def test_optimizer_step_updates_model_and_memory_reducer(self):
        model = tiny_model()
        trainer = LongContextCausalTrainer(
            model, chunk_size=2, memory_slots=2, gradient_checkpointing=True
        )
        optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
        before_model = model.layers[0].attention.q_proj.weight.detach().clone()
        before_reducer = trainer.memory_reducer.queries.detach().clone()
        report = trainer.optimizer_step(
            torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long), optimizer
        )
        self.assertEqual(report["target_count"], 4)
        self.assertEqual(report["chunk_count"], 2)
        self.assertFalse(torch.equal(before_model, model.layers[0].attention.q_proj.weight.detach()))
        self.assertFalse(torch.equal(before_reducer, trainer.memory_reducer.queries.detach()))


if __name__ == "__main__":
    unittest.main()
