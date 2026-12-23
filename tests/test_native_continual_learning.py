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

    def test_reduced_precision_fisher_uses_canonical_fp32_anchor_digest(self):
        class TinyBFloatModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)

            def forward(self, input_ids, labels=None):
                del labels  # _prepare_batch supplies next-token labels to every model.
                inputs = torch.nn.functional.one_hot(input_ids % 8, num_classes=8).to(torch.bfloat16)
                logits = self.proj(inputs)
                loss = logits.float().square().mean()
                return {"language_model_loss": loss, "loss": loss}

        model = TinyBFloatModel()
        fisher = estimate_diagonal_fisher(
            model, [{"input_ids": torch.tensor([[1, 2, 3]])}],
        )
        state = build_ewc_state(model, fisher)
        self.assertEqual(state["schema"], "adgi-ewc-state-v1")
        self.assertTrue(torch.isfinite(ewc_penalty(model, state)).item())

    def test_fisher_estimation_preserves_preexisting_parameter_gradients(self):
        model = self.make_model()
        original = {}
        for name, parameter in model.named_parameters():
            parameter.grad = torch.full_like(parameter, 0.125)
            original[name] = parameter.grad
        estimate_diagonal_fisher(model, self.batches(), max_batches=1)
        for name, parameter in model.named_parameters():
            self.assertIs(parameter.grad, original[name])
            self.assertTrue(torch.equal(parameter.grad, torch.full_like(parameter, 0.125)))

    def test_fisher_failure_restores_preexisting_gradients_and_training_mode(self):
        model = self.make_model()
        model.train()
        original = {}
        for name, parameter in model.named_parameters():
            parameter.grad = torch.full_like(parameter, 0.25)
            original[name] = parameter.grad
        with self.assertRaisesRegex(TypeError, "mapping containing input_ids"):
            estimate_diagonal_fisher(model, [{"not_input_ids": torch.ones(1)}])
        self.assertTrue(model.training)
        for name, parameter in model.named_parameters():
            self.assertIs(parameter.grad, original[name])
            self.assertTrue(torch.equal(parameter.grad, torch.full_like(parameter, 0.25)))

    def test_fisher_estimation_preserves_mixed_submodule_train_eval_modes(self):
        model = self.make_model()
        model.train()
        model.layers[0].attention.eval()
        model.layers[0].ffn_norm.train()
        before = {name: module.training for name, module in model.named_modules()}
        estimate_diagonal_fisher(model, self.batches(), max_batches=1)
        after = {name: module.training for name, module in model.named_modules()}
        self.assertEqual(after, before)

    def test_fisher_failure_preserves_mixed_submodule_train_eval_modes(self):
        model = self.make_model()
        model.train()
        model.layers[0].attention.eval()
        before = {name: module.training for name, module in model.named_modules()}
        with self.assertRaisesRegex(TypeError, "mapping containing input_ids"):
            estimate_diagonal_fisher(model, [{"not_input_ids": torch.ones(1)}])
        after = {name: module.training for name, module in model.named_modules()}
        self.assertEqual(after, before)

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

    def test_combined_lcsi_moe_ewc_training_and_resume(self):
        torch.manual_seed(919)
        config = NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            enable_lcsi=True, ffn_type="moe", moe_num_experts=3, moe_top_k=2,
        )
        model = build_model(config)
        records = {
            "cognitive_state_input_ids": torch.tensor([[[1, 31, 32], [1, 41, 42]]]),
            "cognitive_state_type_ids": torch.tensor([[[0, 1, 1], [0, 2, 2]]]),
            "cognitive_state_attention_mask": torch.tensor([[[1, 1, 1], [1, 1, 0]]]),
            "cognitive_state_mode": "cross_attention",
        }
        batches = [
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]]), **records},
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]]), **records},
        ]
        initial_reader = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if "cognitive_state_cross_q" in name
        }
        initial_router = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if "feed_forward.router" in name
        }
        fisher = estimate_diagonal_fisher(model, batches)
        state = build_ewc_state(model, fisher)
        training_config = NativeTrainingConfig(
            epochs=1, learning_rate=1e-3, seed=919,
            cognitive_state_mode="cross_attention",
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "lcsi-moe-ewc.pt"
            trained = train_native_transformer(
                model, batches, config=training_config,
                checkpoint_path=checkpoint, ewc_state=state, ewc_strength=0.05,
            )
            metrics = trained["history"][-1]
            self.assertGreater(metrics["moe_aux_loss"], 0.0)
            self.assertGreaterEqual(metrics["ewc_penalty"], 0.0)
            self.assertTrue(any(
                not torch.equal(value, model.state_dict()[name])
                for name, value in initial_reader.items()
            ))
            self.assertTrue(any(
                not torch.equal(value, model.state_dict()[name])
                for name, value in initial_router.items()
            ))
            resumed = train_native_transformer(
                build_model(config), batches, config=training_config,
                resume_from=checkpoint, checkpoint_path=checkpoint,
                ewc_strength=0.05,
            )
            self.assertEqual(resumed["completed_epochs"], 2)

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
