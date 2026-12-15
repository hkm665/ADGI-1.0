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

    def test_pre_lcsi_checkpoint_loads_with_identity_read_path(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-model.pt"
            legacy_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            save_native_checkpoint(path, model, optimizer=legacy_optimizer)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            legacy_state = dict(payload["model_state"])
            lcsi_keys = [
                key for key in legacy_state
                if ".cognitive_state_proj." in key or key.endswith(".cognitive_state_gate")
            ]
            self.assertTrue(lcsi_keys)
            for key in lcsi_keys:
                legacy_state.pop(key)
            payload["model_state"] = legacy_state
            torch.save(payload, path)

            restored = build_model(self.config())
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            metadata = load_native_checkpoint(path, restored, optimizer=restored_optimizer)
            self.assertFalse(metadata["optimizer_state_restored"])
            self.assertTrue(all(
                torch.count_nonzero(parameter).item() == 0
                for name, parameter in restored.named_parameters()
                if name.endswith(".cognitive_state_gate")
            ))
            tokens = torch.tensor([[1, 10, 11, 12]])
            state = torch.randn(1, 2, self.config().d_model)
            with torch.no_grad():
                baseline = restored(tokens)["logits"]
                with_state = restored(tokens, cognitive_state_vectors=state)["logits"]
            self.assertTrue(torch.equal(baseline, with_state))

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


if __name__ == "__main__":
    unittest.main()
