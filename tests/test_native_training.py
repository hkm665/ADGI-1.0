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

    def test_pre_lcsi_checkpoint_loads_with_identity_gated_path(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            legacy_state = {
                key: value for key, value in payload["model_state"].items()
                if ".cognitive_state_proj." not in key
                and not key.endswith(".cognitive_state_gate")
            }
            payload["model_state"] = legacy_state
            torch.save(payload, path)

            restored = build_model(self.config())
            metadata = load_native_checkpoint(path, restored)
            self.assertEqual(metadata["schema"], payload["schema"])
            for key, value in model.state_dict().items():
                if ".cognitive_state_proj." not in key and not key.endswith(".cognitive_state_gate"):
                    self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            for layer in restored.layers:
                self.assertEqual(float(layer.cognitive_state_gate.detach().item()), 0.0)

    def test_checkpoint_rejects_partially_missing_lcsi_parameters(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            lcsi_key = next(
                key for key in payload["model_state"]
                if key.endswith(".cognitive_state_gate")
            )
            del payload["model_state"][lcsi_key]
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "parameters do not match"):
                load_native_checkpoint(path, build_model(self.config()))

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

    def test_standard_training_loop_learns_cross_attention_state_reader(self):
        torch.manual_seed(31)
        model = build_model(self.config())
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for layer in model.layers:
            for name in (
                "cognitive_state_cross_q", "cognitive_state_cross_k",
                "cognitive_state_cross_v", "cognitive_state_cross_o",
            ):
                for parameter in getattr(layer, name).parameters():
                    parameter.requires_grad_(True)
            layer.cognitive_state_cross_gate.requires_grad_(True)
        batch = {
            "input_ids": torch.tensor([[1, 10, 11, 12, 13]]),
            "cognitive_state_vectors": torch.randn(1, 3, self.config().d_model),
            "cognitive_state_mask": torch.tensor([[True, True, False]]),
            "cognitive_state_mode": "cross_attention",
        }
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if "cognitive_state_cross_" in name
        }
        with tempfile.TemporaryDirectory() as directory:
            result = train_native_transformer(
                model, [batch, batch],
                config=NativeTrainingConfig(
                    epochs=2, learning_rate=5e-2, weight_decay=0.0, seed=31,
                ),
                validation_batches=[batch],
                checkpoint_path=Path(directory) / "cross-attention.pt",
            )
            self.assertEqual(result["global_step"], 4)
            after = dict(model.named_parameters())
            self.assertTrue(any(
                not torch.equal(value, after[name].detach())
                for name, value in before.items()
            ))
            report = evaluate_native_transformer(model, [batch])
            self.assertEqual(report["batch_count"], 1)

    def test_training_rejects_unimplemented_token_level_cognitive_state_fields(self):
        model = build_model(self.config())
        batch = {
            "input_ids": torch.tensor([[1, 10, 11]]),
            "cognitive_state_input_ids": torch.tensor([[1, 20]]),
        }
        with self.assertRaisesRegex(ValueError, "unsupported batch fields"):
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(epochs=1, max_steps=1),
            )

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
