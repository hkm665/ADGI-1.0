"""End-to-end tests for governed EWC continual Native Transformer learning."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import (
    NativeTrainingConfig,
    load_native_checkpoint,
    train_native_transformer,
)
from adgi.native_continual_learning import (
    build_ewc_state,
    estimate_diagonal_fisher,
    ewc_penalty,
)


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeContinualLearningTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(811)
        return build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))

    def batches(self):
        return [
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
        ]

    def test_fisher_and_ewc_state_are_bound_and_finite(self):
        model = self.make_model()
        model.train()
        fisher = estimate_diagonal_fisher(model, self.batches())
        self.assertTrue(model.training)
        self.assertEqual(fisher["example_count"], 2)
        self.assertTrue(all(torch.isfinite(value).all().item() for value in fisher["fisher"].values()))
        state = build_ewc_state(model, fisher)
        penalty = ewc_penalty(model, state, strength=0.5)
        self.assertTrue(torch.isfinite(penalty).item())
        self.assertAlmostEqual(float(penalty), 0.0, places=7)
        with torch.no_grad():
            first = next(model.parameters())
            first.add_(0.01)
        changed_penalty = ewc_penalty(model, state, strength=0.5)
        self.assertGreater(float(changed_penalty), 0.0)

    def test_fisher_setup_failure_does_not_change_model_mode(self):
        model = self.make_model()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.train()
        with self.assertRaisesRegex(ValueError, "at least one trainable parameter"):
            estimate_diagonal_fisher(model, self.batches())
        self.assertTrue(model.training)

    def test_ewc_training_checkpoint_and_resume_are_end_to_end(self):
        model = self.make_model()
        fisher = estimate_diagonal_fisher(model, self.batches())
        state = build_ewc_state(model, fisher)
        config = NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=811)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "ewc-native.pt"
            first = train_native_transformer(
                model, self.batches(), config=config,
                checkpoint_path=checkpoint, ewc_state=state, ewc_strength=0.25,
            )
            self.assertEqual(first["completed_epochs"], 1)
            self.assertTrue(any(row["ewc_penalty"] >= 0 for row in first["history"]))
            restored_model = self.make_model()
            resumed = train_native_transformer(
                restored_model, self.batches(), config=config,
                resume_from=checkpoint, checkpoint_path=checkpoint,
                ewc_strength=0.25,
            )
            self.assertEqual(resumed["completed_epochs"], 2)
            payload = load_native_checkpoint(
                checkpoint, self.make_model(), require_ewc_state=True,
                expected_ewc_strength=0.25,
                expected_cognitive_state_mode="pooled",
            )
            self.assertEqual(payload["continual_learning_state"]["schema"], "adgi-ewc-state-v1")
            self.assertEqual(
                payload["training_state"]["continual_learning"]["method"],
                "ewc-diagonal-fisher",
            )

    def test_ewc_training_requires_state_and_rejects_strength_mismatch(self):
        model = self.make_model()
        with self.assertRaisesRegex(ValueError, "ewc_state is required"):
            train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(epochs=1),
                ewc_strength=0.1,
            )
        fisher = estimate_diagonal_fisher(model, self.batches())
        state = build_ewc_state(model, fisher)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "ewc-native.pt"
            train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(epochs=1),
                checkpoint_path=checkpoint, ewc_state=state, ewc_strength=0.1,
            )
            with self.assertRaisesRegex(ValueError, "strength"):
                train_native_transformer(
                    self.make_model(), self.batches(),
                    config=NativeTrainingConfig(epochs=1),
                    resume_from=checkpoint, ewc_strength=0.2,
                )


if __name__ == "__main__":
    unittest.main()
