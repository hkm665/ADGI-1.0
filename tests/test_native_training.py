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
    configure_native_lcsi_trainability,
    _is_native_lcsi_parameter_name,
)


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeTrainingTests(unittest.TestCase):
    def config(self):
        return NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        )

    def test_lcsi_parameter_ownership_is_explicit_and_complete(self):
        model = build_model(self.config(enable_lcsi=True))
        all_parameters = dict(model.named_parameters())
        owned = {
            name for name in all_parameters
            if _is_native_lcsi_parameter_name(name)
        }
        expected = {
            name for name in all_parameters
            if name.rsplit(".", 1)[-1] in {
                "cognitive_state_proj", "cognitive_state_gate",
                "cognitive_state_cross_q", "cognitive_state_cross_k",
                "cognitive_state_cross_v", "cognitive_state_cross_o",
                "cognitive_state_cross_gate",
            }
        }
        self.assertTrue(expected)
        self.assertEqual(owned, expected)
        self.assertFalse(_is_native_lcsi_parameter_name("unrelated.cognitive_state_cache"))
        self.assertFalse(_is_native_lcsi_parameter_name("cognitive_state_unregistered.weight"))

    def batches(self):
        return [
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
        ]

    def test_typed_lcsi_records_train_reload_and_cached_generation_end_to_end(self):
        torch.manual_seed(71)
        config = NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            enable_lcsi=True,
        )
        model = build_model(config)
        policy = configure_native_lcsi_trainability(model)
        self.assertGreater(policy["reader_parameters"], 0)
        self.assertGreater(policy["frozen_parameters"], 0)
        self.assertTrue(all(
            parameter.requires_grad
            for name, parameter in model.named_parameters()
            if ".cognitive_state_" in name
        ))
        self.assertTrue(all(
            not parameter.requires_grad
            for name, parameter in model.named_parameters()
            if ".cognitive_state_" not in name
        ))
        base_before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if ".cognitive_state_" not in name
        }
        reader_initial = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if ".cognitive_state_" in name
        }
        records = {
            "cognitive_state_input_ids": torch.tensor([[[1, 31, 32], [1, 41, 42]]]),
            "cognitive_state_type_ids": torch.tensor([[[0, 1, 1], [0, 2, 2]]]),
            "cognitive_state_attention_mask": torch.tensor([[[1, 1, 1], [1, 1, 0]]]),
            "cognitive_state_mode": "cross_attention",
        }
        batch = {"input_ids": torch.tensor([[1, 10, 11, 12]]), **records}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "typed-lcsi.pt"
            result = train_native_transformer(
                model, [batch, batch],
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=5e-2, weight_decay=0.0, seed=71,
                    cognitive_state_mode="cross_attention",
                ),
                validation_batches=[batch],
                checkpoint_path=checkpoint,
            )
            self.assertEqual(result["global_step"], 2)
            self.assertFalse(any(
                not torch.equal(value, model.state_dict()[name])
                for name, value in base_before.items()
            ))
            reader_before_reload = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
                if ".cognitive_state_" in name
            }
            self.assertTrue(any(
                torch.count_nonzero(value).item() > 0
                for name, value in reader_before_reload.items()
                if name.endswith("_gate")
            ))
            self.assertTrue(any(
                not torch.equal(value, model.state_dict()[name])
                for name, value in {
                    key: value for key, value in reader_initial.items()
                    if any(part in key for part in (
                        "cognitive_state_cross_q", "cognitive_state_cross_k",
                        "cognitive_state_cross_v", "cognitive_state_cross_o",
                    ))
                }.items()
            ))
            restored = build_model(config)
            load_native_checkpoint(checkpoint, restored)
            for name, value in reader_before_reload.items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]))
            with self.assertRaisesRegex(ValueError, "cognitive_state_mode"):
                train_native_transformer(
                    restored, [batch],
                    config=NativeTrainingConfig(epochs=1, cognitive_state_mode="pooled"),
                    resume_from=checkpoint,
                )
            generated = restored.generate(
                torch.tensor([[1, 10, 11]]),
                max_new_tokens=2,
                cognitive_state_input_ids=records["cognitive_state_input_ids"],
                cognitive_state_type_ids=records["cognitive_state_type_ids"],
                cognitive_state_attention_mask=records["cognitive_state_attention_mask"],
                cognitive_state_mode="cross_attention",
            )
            self.assertEqual(generated.shape[0], 1)
            self.assertEqual(generated.shape[1], 5)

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

    def test_pre_lcsi_checkpoint_loads_into_explicit_lcsi_model(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-pre-lcsi.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("enable_lcsi")
            torch.save(payload, path)

            restored = build_model(self.config(enable_lcsi=True))
            metadata = load_native_checkpoint(path, restored)
            self.assertEqual(metadata["schema"], payload["schema"])
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            for layer in restored.layers:
                self.assertEqual(float(layer.cognitive_state_gate.detach().item()), 0.0)

    def test_pre_lcsi_checkpoint_skips_unsafe_optimizer_state_restore(self):
        legacy_model = build_model(self.config())
        legacy_optimizer = torch.optim.AdamW(legacy_model.parameters(), lr=1e-3)
        batch = self.batches()[0]
        legacy_model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
        legacy_optimizer.step()
        self.assertTrue(legacy_optimizer.state)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-with-optimizer.pt"
            save_native_checkpoint(path, legacy_model, optimizer=legacy_optimizer)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("enable_lcsi")
            torch.save(payload, path)

            target = build_model(self.config(enable_lcsi=True))
            target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
            metadata = load_native_checkpoint(path, target, optimizer=target_optimizer)
            self.assertTrue(metadata["legacy_lcsi_checkpoint"])
            self.assertFalse(metadata["optimizer_state_restored"])
            self.assertEqual(len(target_optimizer.state), 0)
            for key, value in legacy_model.state_dict().items():
                self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_legacy_config_without_lcsi_flag_loads_as_baseline(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-config.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("enable_lcsi")
            torch.save(payload, path)
            restored = build_model(self.config())
            load_native_checkpoint(path, restored)
            self.assertTrue(all(torch.equal(value, restored.state_dict()[key])
                                for key, value in model.state_dict().items()))

    def test_legacy_lcsi_config_without_flag_is_inferred_from_state_dict(self):
        model = build_model(self.config(enable_lcsi=True))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-lcsi-config.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("enable_lcsi")
            torch.save(payload, path)
            restored = build_model(self.config(enable_lcsi=True))
            load_native_checkpoint(path, restored)
            self.assertTrue(all(torch.equal(value, restored.state_dict()[key])
                                for key, value in model.state_dict().items()))

    def test_checkpoint_rejects_partially_missing_lcsi_parameters(self):
        model = build_model(self.config(enable_lcsi=True))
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
                load_native_checkpoint(path, build_model(self.config(enable_lcsi=True)))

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

    def test_lcsi_trainability_freezes_backbone_by_default(self):
        model = build_model(self.config(enable_lcsi=True))
        summary = configure_native_lcsi_trainability(model)
        self.assertGreater(summary["reader_parameters"], 0)
        self.assertGreater(summary["frozen_parameters"], 0)
        for name, parameter in model.named_parameters():
            if "cognitive_state_" in name:
                self.assertTrue(parameter.requires_grad, name)
            else:
                self.assertFalse(parameter.requires_grad, name)
        configure_native_lcsi_trainability(
            model, train_base=True, train_shared_state_embeddings=True,
        )
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_standard_trainer_learns_pooled_and_cross_attention_lcsi_readers(self):
        for mode in ("pooled", "cross_attention"):
            with self.subTest(mode=mode):
                torch.manual_seed(41)
                model = build_model(self.config(enable_lcsi=True))
                for name, parameter in model.named_parameters():
                    parameter.requires_grad_(name.startswith("layers.") and (
                        "cognitive_state_" in name
                    ))
                batch = {
                    "input_ids": torch.tensor([[1, 10, 11, 12, 13]]),
                    "cognitive_state_vectors": torch.randn(1, 3, self.config().d_model),
                    "cognitive_state_mask": torch.tensor([[True, True, False]]),
                    "cognitive_state_mode": mode,
                }
                before = {
                    name: parameter.detach().clone()
                    for name, parameter in model.named_parameters()
                    if "cognitive_state_" in name
                }
                with tempfile.TemporaryDirectory() as directory:
                    result = train_native_transformer(
                        model, [batch, batch],
                        config=NativeTrainingConfig(
                            epochs=2, learning_rate=5e-2, weight_decay=0.0, seed=41,
                            cognitive_state_mode=mode,
                        ),
                        validation_batches=[batch],
                        checkpoint_path=Path(directory) / f"lcsi-{mode}.pt",
                    )
                    self.assertEqual(result["global_step"], 4)
                    after = dict(model.named_parameters())
                    self.assertTrue(any(
                        not torch.equal(value, after[name].detach())
                        for name, value in before.items()
                    ))
                    report = evaluate_native_transformer(model, [batch])
                    self.assertEqual(report["batch_count"], 1)

    def test_training_batch_mode_must_match_declared_training_config(self):
        model = build_model(self.config(enable_lcsi=True))
        batch = {
            "input_ids": torch.tensor([[1, 10, 11]]),
            "cognitive_state_vectors": torch.randn(1, 2, self.config().d_model),
            "cognitive_state_mode": "cross_attention",
        }
        with self.assertRaisesRegex(ValueError, "does not match NativeTrainingConfig"):
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(epochs=1, cognitive_state_mode="pooled"),
            )

    def test_training_batch_rejects_lcsi_mode_without_state_vectors(self):
        model = build_model(self.config(enable_lcsi=True))
        batch = {
            "input_ids": torch.tensor([[1, 10, 11]]),
            "cognitive_state_mode": "cross_attention",
        }
        with self.assertRaisesRegex(ValueError, "requires cognitive_state_vectors"):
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
