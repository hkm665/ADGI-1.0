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
    evaluate_native_transformer,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_transformer,
)


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeTrainingTests(unittest.TestCase):
    def config(self):
        return NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        )

    def batches(self):
        return [
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
        ]

    def test_checkpoint_round_trip_restores_model_and_optimizer(self):
        model = build_model(self.config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = self.batches()[0]
        model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model.pt"
            save_native_checkpoint(
                path, model, optimizer=optimizer,
                training_state={"completed_epochs": 2, "global_step": 7},
                tokenizer_metadata={"kind": "byte", "version": 1},
            )
            restored = build_model(self.config())
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            metadata = load_native_checkpoint(path, restored, optimizer=restored_optimizer)
            self.assertEqual(metadata["training_state"]["global_step"], 7)
            self.assertEqual(metadata["tokenizer_metadata"]["kind"], "byte")
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))

    def test_checkpoint_rejects_configuration_mismatch(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_native_checkpoint(path, model)
            other = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=2, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            ))
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_native_checkpoint(path, other)

    def test_training_updates_weights_and_writes_checkpoint(self):
        torch.manual_seed(4)
        model = build_model(self.config())
        before = model.token_embedding.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trained.pt"
            result = train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(
                    epochs=2, learning_rate=1e-3,
                    gradient_accumulation_steps=2, seed=4,
                ),
                validation_batches=self.batches(),
                checkpoint_path=path,
                tokenizer_metadata={"kind": "byte"},
            )
            self.assertEqual(result["global_step"], 2)
            self.assertTrue(path.is_file())
            self.assertFalse(torch.equal(before, model.token_embedding.weight))
            resumed = build_model(self.config())
            optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
            state = load_native_checkpoint(path, resumed, optimizer=optimizer)
            self.assertEqual(state["training_state"]["completed_epochs"], 2)

    def test_evaluation_restores_training_mode_and_rejects_empty_data(self):
        model = build_model(self.config()).train()
        report = evaluate_native_transformer(model, self.batches())
        self.assertEqual(report["batch_count"], 2)
        self.assertTrue(model.training)
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate_native_transformer(model, [])

    def test_resume_restores_progress_and_rejects_changed_corpus_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            model = build_model(self.config())
            train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=3),
                checkpoint_path=path,
                tokenizer_metadata={"corpus_fingerprint": "same"},
            )
            resumed = build_model(self.config())
            with self.assertRaisesRegex(ValueError, "corpus"):
                train_native_transformer(
                    resumed, self.batches(),
                    config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=3),
                    resume_from=path,
                    tokenizer_metadata={"corpus_fingerprint": "changed"},
                )
            optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
            result = train_native_transformer(
                resumed, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=3),
                resume_from=path,
                checkpoint_path=path,
                optimizer=optimizer,
                tokenizer_metadata={"corpus_fingerprint": "same"},
            )
            self.assertEqual(result["global_step"], 4)
            self.assertEqual(result["history"][-1]["epoch"], 2)

    def test_non_finite_training_metadata_is_rejected(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "non-finite"):
                save_native_checkpoint(
                    Path(directory) / "bad.pt", model,
                    training_state={"loss": float("nan")},
                )



    def test_ewc_fisher_anchor_penalty_and_gradient(self):
        from adgi.native_continual_learning import (
            build_ewc_state, estimate_diagonal_fisher, ewc_penalty,
        )
        model = build_model(self.config())
        batches = self.batches()
        was_training = model.training
        fisher = estimate_diagonal_fisher(model, batches, max_batches=1)
        self.assertEqual(fisher["batch_count"], 1)
        self.assertEqual(fisher["example_count"], 1)
        self.assertEqual(model.training, was_training)
        state = build_ewc_state(model, fisher)
        zero = ewc_penalty(model, state)
        self.assertAlmostEqual(float(zero.item()), 0.0, places=7)
        with torch.no_grad():
            parameter = next(model.parameters())
            parameter.add_(0.01)
        penalty = ewc_penalty(model, state, strength=2.0)
        self.assertGreater(float(penalty.item()), 0.0)
        model.zero_grad(set_to_none=True)
        penalty.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all().item()
                            for p in model.parameters()))

    def test_ewc_rejects_mismatched_model_parameters(self):
        from adgi.native_continual_learning import (
            build_ewc_state, estimate_diagonal_fisher, ewc_penalty,
        )
        model = build_model(self.config())
        state = build_ewc_state(model, estimate_diagonal_fisher(model, self.batches()))
        other = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=64, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=128, max_seq_len=16, dropout=0.0,
        ))
        with self.assertRaisesRegex(ValueError, "parameter names"):
            ewc_penalty(other, state)


    def test_native_training_accepts_opt_in_ewc_state(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        model = build_model(self.config())
        state = build_ewc_state(model, estimate_diagonal_fisher(model, self.batches(), max_batches=1))
        result = train_native_transformer(
            model, self.batches(),
            config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=9),
            ewc_state=state, ewc_strength=0.1,
        )
        self.assertEqual(result["global_step"], 2)
        self.assertIn("language_model_loss", result["history"][-1])
        self.assertIn("ewc_penalty", result["history"][-1])
        self.assertGreaterEqual(result["history"][-1]["ewc_penalty"], 0.0)

    def test_ewc_state_is_persisted_and_restored_on_resume(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ewc-resume.pt"
            model = build_model(self.config())
            ewc_state = build_ewc_state(model, estimate_diagonal_fisher(model, self.batches(), max_batches=1))
            train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=13),
                checkpoint_path=path, ewc_state=ewc_state, ewc_strength=0.2,
            )
            restored_model = build_model(self.config())
            result = train_native_transformer(
                restored_model, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=13),
                resume_from=path, checkpoint_path=path, ewc_strength=0.2,
            )
            self.assertEqual(result["completed_epochs"], 2)
            self.assertEqual(result["history"][-1]["epoch"], 2)

    def test_corrupt_ewc_checkpoint_is_rejected_before_model_mutation(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        model = build_model(self.config())
        state = build_ewc_state(model, estimate_diagonal_fisher(model, self.batches(), max_batches=1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt-ewc.pt"
            save_native_checkpoint(path, model, continual_learning_state=state)
            payload = torch.load(path, weights_only=True)
            key = next(iter(payload["continual_learning_state"]["fisher"]))
            payload["continual_learning_state"]["fisher"][key].view(-1)[0] = -1
            torch.save(payload, path)
            target = build_model(self.config())
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "invalid EWC checkpoint tensors"):
                load_native_checkpoint(path, target)
            self.assertTrue(all(torch.equal(value, target.state_dict()[name])
                                for name, value in before.items()))


    def test_ewc_checkpoint_parameter_shape_is_checked_before_model_mutation(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        model = build_model(self.config())
        state = build_ewc_state(model, estimate_diagonal_fisher(model, self.batches(), max_batches=1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong-ewc-shape.pt"
            save_native_checkpoint(path, model, continual_learning_state=state)
            payload = torch.load(path, weights_only=True)
            key = next(iter(payload["continual_learning_state"]["fisher"]))
            payload["continual_learning_state"]["fisher"][key] = torch.zeros(1)
            payload["continual_learning_state"]["anchor"][key] = torch.zeros(1)
            torch.save(payload, path)
            target = build_model(self.config())
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "shape does not match target model"):
                load_native_checkpoint(path, target)
            self.assertTrue(all(torch.equal(value, target.state_dict()[name])
                                for name, value in before.items()))

    def test_mismatched_resume_ewc_state_is_rejected_before_model_mutation(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ewc-identity.pt"
            source = build_model(self.config())
            state = build_ewc_state(source, estimate_diagonal_fisher(source, self.batches(), max_batches=1))
            train_native_transformer(
                source, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3),
                checkpoint_path=path, ewc_state=state, ewc_strength=0.1,
            )
            wrong = {
                "schema": state["schema"],
                "fisher": {k: v.clone() for k, v in state["fisher"].items()},
                "anchor": {k: v.clone() for k, v in state["anchor"].items()},
                "anchor_batch_count": state["anchor_batch_count"],
            }
            first_key = next(iter(wrong["fisher"]))
            wrong["fisher"][first_key].view(-1)[0] += 1
            target = build_model(self.config())
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
                train_native_transformer(
                    target, self.batches(),
                    config=NativeTrainingConfig(epochs=1, learning_rate=1e-3),
                    resume_from=path, ewc_state=wrong, ewc_strength=0.1,
                )
            self.assertTrue(all(torch.equal(value, target.state_dict()[name])
                                for name, value in before.items()))

    def test_native_training_rejects_ewc_strength_without_state(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "non-ewc.pt"
            save_native_checkpoint(path, model, training_state={
                "completed_epochs": 1, "global_step": 1,
                "continual_learning": {"method": "disabled", "strength": 0.0},
            })
            target = build_model(self.config())
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "does not record an active EWC run"):
                train_native_transformer(
                    target, self.batches(),
                    config=NativeTrainingConfig(epochs=1),
                    resume_from=path, ewc_strength=0.1,
                )
            self.assertTrue(all(torch.equal(value, target.state_dict()[name])
                                for name, value in before.items()))

if __name__ == "__main__":
    unittest.main()
