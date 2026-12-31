import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import (
    NativeTrainingConfig,
    _named_tensor_sha256,
    evaluate_native_transformer,
    load_native_checkpoint,
    native_lcsi_parameter_manifest,
    save_native_checkpoint,
    train_native_transformer,
    configure_native_lcsi_trainability,
)


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeTrainingTests(unittest.TestCase):
    def config(self, **overrides):
        values = dict(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        )
        values.update(overrides)
        return NativeTransformerConfig(**values)

    def batches(self):
        return [
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
            {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])},
        ]

    def test_best_validation_checkpoint_preserves_best_epoch_and_final_checkpoint(self):
        model = build_model(self.config())
        batch = self.batches()[0]
        with tempfile.TemporaryDirectory() as directory:
            final_path = Path(directory) / "final.pt"
            best_path = Path(directory) / "best.pt"
            validation_losses = iter((3.2, 2.8, 3.0))
            validation_states = []

            def fake_evaluate(current_model, *args, **kwargs):
                validation_states.append({
                    name: value.detach().clone()
                    for name, value in current_model.state_dict().items()
                })
                return {
                    "loss": next(validation_losses),
                    "objective_loss": 0.0,
                    "moe_aux_loss": 0.0,
                    "batch_count": 1,
                    "target_token_count": 4,
                }

            with patch("adgi.native_training.evaluate_native_transformer", side_effect=fake_evaluate):
                result = train_native_transformer(
                    model, [batch],
                    config=NativeTrainingConfig(
                        epochs=3, learning_rate=1e-2, weight_decay=0.0, seed=83,
                    ),
                    validation_batches=[batch],
                    checkpoint_path=final_path,
                    best_checkpoint_path=best_path,
                )

            self.assertEqual(result["best_validation_epoch"], 2)
            self.assertAlmostEqual(result["best_validation_loss"], 2.8)
            self.assertEqual(result["best_checkpoint"], str(best_path))
            best_model = build_model(self.config())
            best_payload = load_native_checkpoint(best_path, best_model)
            final_model = build_model(self.config())
            load_native_checkpoint(final_path, final_model)
            for name, expected in validation_states[1].items():
                self.assertTrue(torch.equal(expected, best_model.state_dict()[name]), name)
            self.assertTrue(any(
                not torch.equal(best_model.state_dict()[name], final_model.state_dict()[name])
                for name in best_model.state_dict()
            ))
            self.assertEqual(
                best_payload["training_state"]["best_validation"]["epoch"], 2
            )

    def test_resume_rejects_missing_historical_best_checkpoint(self):
        model = build_model(self.config())
        batch = self.batches()[0]
        with tempfile.TemporaryDirectory() as directory:
            resume_path = Path(directory) / "resume.pt"
            missing_best_path = Path(directory) / "missing-best.pt"
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=1e-2, weight_decay=0.0, seed=84,
                ),
                validation_batches=[batch],
                checkpoint_path=resume_path,
                best_checkpoint_path=Path(directory) / "best.pt",
            )
            with self.assertRaisesRegex(ValueError, "weights file is missing"):
                train_native_transformer(
                    build_model(self.config()), [batch],
                    config=NativeTrainingConfig(
                        epochs=1, learning_rate=1e-2, weight_decay=0.0, seed=84,
                    ),
                    validation_batches=[batch],
                    checkpoint_path=Path(directory) / "resumed.pt",
                    best_checkpoint_path=missing_best_path,
                    resume_from=resume_path,
                )

    def test_resume_rejects_stale_best_checkpoint_from_later_epoch(self):
        model = build_model(self.config())
        batch = self.batches()[0]
        with tempfile.TemporaryDirectory() as directory:
            resume_path = Path(directory) / "resume.pt"
            best_path = Path(directory) / "best.pt"
            losses = iter((1.0, 2.0))

            def fake_evaluate(*args, **kwargs):
                return {"loss": next(losses), "target_token_count": 1}

            with patch("adgi.native_training.evaluate_native_transformer", side_effect=fake_evaluate):
                train_native_transformer(
                    model, [batch],
                    config=NativeTrainingConfig(
                        epochs=2, learning_rate=1e-2, weight_decay=0.0, seed=85,
                    ),
                    validation_batches=[batch],
                    checkpoint_path=resume_path,
                    best_checkpoint_path=best_path,
                )
            # The final checkpoint is valid, but it is not the weights snapshot
            # from the earlier best epoch. Simulate a stale/overwritten .best file.
            best_path.write_bytes(resume_path.read_bytes())
            with self.assertRaisesRegex(ValueError, "does not match the historical best epoch"):
                train_native_transformer(
                    build_model(self.config()), [batch],
                    config=NativeTrainingConfig(
                        epochs=1, learning_rate=1e-2, weight_decay=0.0, seed=85,
                    ),
                    validation_batches=[batch],
                    checkpoint_path=Path(directory) / "resumed.pt",
                    best_checkpoint_path=best_path,
                    resume_from=resume_path,
                )

    def test_named_tensor_digest_uses_logical_view_not_backing_storage(self):
        backing = torch.tensor([90.0, 91.0, 2.0, 3.0, 4.0, 5.0, 96.0])
        view = backing[2:6]
        standalone = torch.tensor([2.0, 3.0, 4.0, 5.0])
        self.assertTrue(view.is_contiguous())
        self.assertNotEqual(view.untyped_storage().nbytes(), view.numel() * view.element_size())
        self.assertEqual(
            _named_tensor_sha256({"weight": view}),
            _named_tensor_sha256({"weight": standalone}),
        )

    def test_evaluation_does_not_advance_global_rng(self):
        model = build_model(self.config())
        torch.manual_seed(8123)
        expected = torch.rand(4)
        torch.manual_seed(8123)

        def validation_batches():
            # DataLoader iterator construction can consume the global generator.
            torch.rand(19)
            yield {"input_ids": torch.tensor([[1, 10, 11, 12]])}

        evaluate_native_transformer(model, validation_batches())
        actual = torch.rand(4)
        self.assertTrue(torch.equal(actual, expected))

    def test_evaluation_restores_global_rng_when_validation_raises(self):
        model = build_model(self.config())
        torch.manual_seed(9127)
        expected = torch.rand(4)
        torch.manual_seed(9127)

        def broken_validation_batches():
            torch.rand(23)
            raise RuntimeError("synthetic validation failure")
            yield  # pragma: no cover

        with self.assertRaisesRegex(RuntimeError, "synthetic validation failure"):
            evaluate_native_transformer(model, broken_validation_batches())
        actual = torch.rand(4)
        self.assertTrue(torch.equal(actual, expected))

    def test_external_optimizer_must_match_adamw_and_weight_decay_config(self):
        model = build_model(self.config())
        batch = self.batches()[0]
        config = NativeTrainingConfig(
            epochs=1, learning_rate=1e-3, weight_decay=0.02, max_steps=1
        )

        mismatched = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.01
        )
        with self.assertRaisesRegex(ValueError, "weight_decay does not match"):
            train_native_transformer(model, [batch], config=config, optimizer=mismatched)

        unsupported = torch.optim.SGD(model.parameters(), lr=1e-3)
        with self.assertRaisesRegex(TypeError, "requires a torch.optim.AdamW"):
            train_native_transformer(model, [batch], config=config, optimizer=unsupported)

        matching = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.02
        )
        result = train_native_transformer(
            model, [batch], config=config, optimizer=matching
        )
        self.assertEqual(result["global_step"], 1)

        incomplete_model = build_model(self.config())
        trainable = [parameter for parameter in incomplete_model.parameters() if parameter.requires_grad]
        incomplete = torch.optim.AdamW(
            trainable[:-1], lr=1e-3, weight_decay=0.02
        )
        with self.assertRaisesRegex(ValueError, "missing 1 trainable model parameter"):
            train_native_transformer(
                incomplete_model, [batch], config=config, optimizer=incomplete
            )

    def test_checkpoint_rejects_optimizer_parameter_order_mismatch_before_mutation(self):
        source_model = build_model(self.config())
        source_optimizer = torch.optim.AdamW(
            list(reversed(list(source_model.parameters()))),
            lr=1e-3,
            weight_decay=0.01,
        )
        for parameter in source_model.parameters():
            parameter.grad = torch.ones_like(parameter)
        source_optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "reordered-optimizer.pt"
            save_native_checkpoint(
                checkpoint, source_model, optimizer=source_optimizer
            )

            target_model = build_model(self.config())
            target_optimizer = torch.optim.AdamW(
                target_model.parameters(), lr=1e-3, weight_decay=0.01
            )
            before = {
                name: parameter.detach().clone()
                for name, parameter in target_model.named_parameters()
            }
            with self.assertRaisesRegex(ValueError, "parameter identity/order"):
                load_native_checkpoint(
                    checkpoint, target_model, optimizer=target_optimizer
                )
            self.assertTrue(all(
                torch.equal(before[name], parameter.detach())
                for name, parameter in target_model.named_parameters()
            ))
            self.assertEqual(len(target_optimizer.state), 0)

    def test_checkpoint_writer_rejects_non_finite_model_and_optimizer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            model = build_model(self.config())
            with torch.no_grad():
                next(model.parameters()).view(-1)[0] = float("inf")
            with self.assertRaisesRegex(ValueError, "model state contains non-finite values"):
                save_native_checkpoint(Path(directory) / "bad-model.pt", model)

            model = build_model(self.config())
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            batch = self.batches()[0]
            model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
            optimizer.step()
            first_state = next(iter(optimizer.state.values()))
            first_state["exp_avg_sq"].view(-1)[0] = float("nan")
            with self.assertRaisesRegex(ValueError, "optimizer state contains non-finite tensor values"):
                save_native_checkpoint(
                    Path(directory) / "bad-optimizer.pt", model, optimizer=optimizer
                )

    def test_checkpoint_rejects_non_finite_model_weights_before_mutation(self):
        source_model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "non-finite-model.pt"
            save_native_checkpoint(checkpoint, source_model)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            weight_name = next(
                name for name, tensor in payload["model_state"].items()
                if tensor.is_floating_point()
            )
            payload["model_state"][weight_name].view(-1)[0] = float("nan")
            torch.save(payload, checkpoint)

            target_model = build_model(self.config())
            before = {
                name: parameter.detach().clone()
                for name, parameter in target_model.named_parameters()
            }
            with self.assertRaisesRegex(ValueError, "model state contains non-finite values"):
                load_native_checkpoint(checkpoint, target_model)
            self.assertTrue(all(
                torch.equal(before[name], parameter.detach())
                for name, parameter in target_model.named_parameters()
            ))

    def test_checkpoint_rejects_non_finite_optimizer_slots_before_mutation(self):
        source_model = build_model(self.config())
        source_optimizer = torch.optim.AdamW(source_model.parameters(), lr=1e-3)
        source_model(**{**self.batches()[0], "labels": self.batches()[0]["input_ids"]})["loss"].backward()
        source_optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "non-finite-optimizer.pt"
            save_native_checkpoint(checkpoint, source_model, optimizer=source_optimizer)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            first_slot = next(iter(payload["optimizer_state"]["state"].values()))
            first_slot["exp_avg"][0].fill_(float("nan"))
            torch.save(payload, checkpoint)

            target_model = build_model(self.config())
            target_optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-3)
            before = {
                name: parameter.detach().clone()
                for name, parameter in target_model.named_parameters()
            }
            with self.assertRaisesRegex(ValueError, "non-finite tensor values"):
                load_native_checkpoint(checkpoint, target_model, optimizer=target_optimizer)
            self.assertTrue(all(
                torch.equal(before[name], parameter.detach())
                for name, parameter in target_model.named_parameters()
            ))
            self.assertEqual(len(target_optimizer.state), 0)

    def test_checkpoint_rejects_invalid_or_changed_adamw_hyperparameters(self):
        source_model = build_model(self.config())
        source_optimizer = torch.optim.AdamW(source_model.parameters(), lr=1e-3)
        source_model(**{**self.batches()[0], "labels": self.batches()[0]["input_ids"]})["loss"].backward()
        source_optimizer.step()

        for mutate, message in (
            (lambda group: group.__setitem__("lr", float("nan")), "invalid lr"),
            (lambda group: group.__setitem__("betas", (0.8, 0.99)), "betas does not match"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "invalid-optimizer-groups.pt"
                save_native_checkpoint(checkpoint, source_model, optimizer=source_optimizer)
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                mutate(payload["optimizer_state"]["param_groups"][0])
                torch.save(payload, checkpoint)

                target_model = build_model(self.config())
                target_optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-3)
                before = {
                    name: parameter.detach().clone()
                    for name, parameter in target_model.named_parameters()
                }
                with self.assertRaisesRegex(ValueError, message):
                    load_native_checkpoint(checkpoint, target_model, optimizer=target_optimizer)
                self.assertTrue(all(
                    torch.equal(before[name], parameter.detach())
                    for name, parameter in target_model.named_parameters()
                ))
                self.assertEqual(len(target_optimizer.state), 0)

    def test_legacy_optimizer_checkpoint_requires_explicit_parameter_order_opt_in(self):
        source_model = build_model(self.config())
        source_optimizer = torch.optim.AdamW(
            source_model.parameters(), lr=1e-3, weight_decay=0.01
        )
        for parameter in source_model.parameters():
            parameter.grad = torch.ones_like(parameter)
        source_optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy-no-optimizer-manifest.pt"
            save_native_checkpoint(
                checkpoint, source_model, optimizer=source_optimizer
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload.pop("optimizer_parameter_manifest")
            torch.save(payload, checkpoint)

            target_model = build_model(self.config())
            target_optimizer = torch.optim.AdamW(
                target_model.parameters(), lr=1e-3, weight_decay=0.01
            )
            before = {
                name: parameter.detach().clone()
                for name, parameter in target_model.named_parameters()
            }
            with self.assertRaisesRegex(ValueError, "no optimizer parameter identity manifest"):
                load_native_checkpoint(
                    checkpoint, target_model, optimizer=target_optimizer
                )
            self.assertTrue(all(
                torch.equal(before[name], parameter.detach())
                for name, parameter in target_model.named_parameters()
            ))
            self.assertEqual(len(target_optimizer.state), 0)

            metadata = load_native_checkpoint(
                checkpoint, target_model, optimizer=target_optimizer,
                allow_legacy_optimizer_parameter_order=True,
            )
            self.assertTrue(metadata["optimizer_state_restored"])

    def test_training_config_rejects_non_integer_counts_and_invalid_numeric_values(self):
        invalid_counts = (
            {"epochs": 1.5},
            {"warmup_steps": True},
            {"gradient_accumulation_steps": 2.5},
            {"max_steps": False},
            {"seed": True},
        )
        for overrides in invalid_counts:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    NativeTrainingConfig(**overrides).validate()
        invalid_numeric = (
            {"learning_rate": float("nan")},
            {"learning_rate": True},
            {"weight_decay": float("inf")},
            {"grad_clip_norm": 0.0},
        )
        for overrides in invalid_numeric:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    NativeTrainingConfig(**overrides).validate()

    def test_lcsi_manifest_uses_exact_parameter_allowlist_and_covers_all_reader_weights(self):
        model = build_model(self.config(enable_lcsi=True))
        manifest = native_lcsi_parameter_manifest(model)
        expected_segments = {
            "cognitive_state_proj", "cognitive_state_gate",
            "cognitive_state_cross_q", "cognitive_state_cross_k",
            "cognitive_state_cross_v", "cognitive_state_cross_o",
            "cognitive_state_cross_gate",
        }
        expected = {
            name for name, _ in model.named_parameters()
            if any(part in expected_segments for part in name.split("."))
        }
        self.assertSetEqual(set(manifest["reader_parameter_names"]), expected)
        self.assertTrue(expected)
        self.assertSetEqual(
            set(manifest["lcsi_state_dict_keys"]),
            {
                key for key in model.state_dict()
                if any(part in expected_segments for part in key.split("."))
                or key.startswith("cognitive_state_record_mlp.")
                or key.startswith("cognitive_state_record_norm.")
            },
        )
        expected_private_encoder = {
            name for name, _ in model.named_parameters()
            if name.startswith("cognitive_state_record_mlp.")
            or name.startswith("cognitive_state_record_norm.")
        }
        self.assertSetEqual(
            set(manifest["private_encoder_parameter_names"]),
            expected_private_encoder,
        )
        model.layers[0].register_parameter(
            "unregistered_cognitive_state_probe",
            torch.nn.Parameter(torch.ones(self.config().d_model)),
        )
        model.layers[0].unrelated = torch.nn.Module()
        model.layers[0].unrelated.register_parameter(
            "cognitive_state_gate",
            torch.nn.Parameter(torch.ones(())),
        )
        near_miss = native_lcsi_parameter_manifest(model)
        self.assertNotIn(
            "layers.0.unregistered_cognitive_state_probe",
            near_miss["reader_parameter_names"],
        )
        self.assertNotIn(
            "layers.0.unrelated.cognitive_state_gate",
            near_miss["reader_parameter_names"],
        )

    def test_typed_lcsi_replay_metadata_runs_through_training_step(self):
        from adgi.native_replay import ApprovedReplayBuffer

        config = self.config(enable_lcsi=True)
        model = build_model(config)
        replay = ApprovedReplayBuffer(max_examples=4, max_tokens=32)
        example = {
            "input_ids": torch.tensor([1, 10, 11, 12]),
            "attention_mask": torch.ones(4, dtype=torch.long),
            "labels": torch.tensor([1, 10, 11, 12]),
            "cognitive_state_input_ids": torch.tensor([[1, 31, 32], [1, 41, 0]]),
            "cognitive_state_type_ids": torch.tensor([[0, 1, 1], [0, 2, 0]]),
            "cognitive_state_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
            "cognitive_state_mode": "cross_attention",
        }
        provenance = {
            "approval_id": "review-lcsi-replay",
            "source_id": "approved-lcsi-case",
            "source_dataset_sha256": "a" * 64,
            "task_family": "dialogue-state",
            "source_split": "train",
            "training_eligible": True,
        }
        self.assertTrue(replay.add(example, provenance=provenance)["accepted"])
        result = train_native_transformer(
            model,
            self.batches()[:1],
            config=NativeTrainingConfig(
                epochs=1, learning_rate=1e-3, seed=913,
                cognitive_state_mode="cross_attention",
            ),
            replay_buffer=replay,
            replay_count=1,
            replay_seed=17,
        )
        self.assertEqual(result["history"][-1]["replay_batch_count"], 1)
        self.assertEqual(result["history"][-1]["current_batch_count"], 1)
        self.assertEqual(result["history"][-1]["batch_count"], 2)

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
            if (".cognitive_state_" in name or name.startswith("cognitive_state_record_"))
        ))
        self.assertTrue(all(
            not parameter.requires_grad
            for name, parameter in model.named_parameters()
            if not (".cognitive_state_" in name or name.startswith("cognitive_state_record_"))
        ))
        base_before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if not (".cognitive_state_" in name or name.startswith("cognitive_state_record_"))
        }
        reader_initial = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if (".cognitive_state_" in name or name.startswith("cognitive_state_record_"))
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
                if (".cognitive_state_" in name or name.startswith("cognitive_state_record_"))
            }
            self.assertTrue(any(
                torch.count_nonzero(value).item() > 0
                for name, value in reader_before_reload.items()
                if name.endswith("_gate")
            ))
            self.assertTrue(any(
                not torch.equal(value, model.state_dict()[name])
                for name, value in reader_initial.items()
                if name.startswith("cognitive_state_record_")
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

    def test_typed_record_encoder_is_order_aware_and_padding_invariant(self):
        model = build_model(self.config(enable_lcsi=True)).eval()
        with torch.no_grad():
            tokens = torch.tensor([[[10, 11, 12], [12, 11, 10]]])
            types = torch.zeros_like(tokens)
            mask = torch.ones_like(tokens)
            embedded = model.token_embedding(tokens) + model.context_type_embedding(types)
            expected_mean = embedded.mean(dim=2)
            initial, _ = model.encode_cognitive_state_records(tokens, types, mask)
            self.assertTrue(torch.allclose(initial, expected_mean, atol=1e-6, rtol=1e-6))
            torch.nn.init.normal_(model.cognitive_state_record_mlp[2].weight)
            torch.nn.init.normal_(model.cognitive_state_record_mlp[2].bias)
            ordered, _ = model.encode_cognitive_state_records(tokens, types, mask)
            self.assertFalse(torch.allclose(ordered[:, 0], ordered[:, 1]))

            padded_tokens = torch.tensor([[[0, 10, 11, 12]]])
            padded_types = torch.zeros_like(padded_tokens)
            padded_mask = torch.tensor([[[0, 1, 1, 1]]])
            padded, _ = model.encode_cognitive_state_records(
                padded_tokens, padded_types, padded_mask
            )
            self.assertTrue(torch.allclose(
                ordered[:, :1], padded, atol=1e-6, rtol=1e-6
            ))

    def test_lcsi_manifest_includes_root_record_encoder_parameters(self):
        model = build_model(self.config(enable_lcsi=True))
        manifest = native_lcsi_parameter_manifest(model)
        expected = {
            "cognitive_state_record_norm.weight",
            "cognitive_state_record_mlp.0.weight",
            "cognitive_state_record_mlp.0.bias",
            "cognitive_state_record_mlp.2.weight",
            "cognitive_state_record_mlp.2.bias",
        }
        self.assertTrue(expected.issubset(set(manifest["private_encoder_parameter_names"])))
        self.assertTrue(expected.issubset(set(manifest["lcsi_state_dict_keys"])))

    def test_missing_optimizer_state_rejects_before_model_mutation(self):
        source = build_model(self.config())
        target = build_model(self.config())
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.add_(0.25)
        before = {
            name: value.detach().clone()
            for name, value in target.state_dict().items()
        }
        optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "without-optimizer.pt"
            save_native_checkpoint(path, source)
            with self.assertRaisesRegex(ValueError, "does not contain optimizer state"):
                load_native_checkpoint(path, target, optimizer=optimizer)
        for name, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_checkpoint_round_trip_preserves_stateful_data_source_cursor(self):
        model = build_model(self.config())
        target = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data-source.pt"
            save_native_checkpoint(
                path, model,
                data_source_state={
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": "dataset-sha256:abc123",
                    "sampler_fingerprint": "sampler-v1:seed-17",
                    "epoch": 3,
                    "cursor": 128,
                    "generator_state": torch.tensor([1, 2, 3], dtype=torch.uint8),
                },
            )
            restored = load_native_checkpoint(path, target)
            state = restored["data_source_state"]
            self.assertEqual(state["source_fingerprint"], "dataset-sha256:abc123")
            self.assertEqual(state["sampler_fingerprint"], "sampler-v1:seed-17")
            self.assertEqual(state["epoch"], 3)
            self.assertEqual(state["cursor"], 128)
            self.assertTrue(torch.equal(
                state["generator_state"], torch.tensor([1, 2, 3], dtype=torch.uint8)
            ))

    def test_required_data_source_state_is_rejected_before_model_mutation(self):
        source = build_model(self.config())
        target = build_model(self.config())
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.add_(0.25)
        before = {name: value.detach().clone() for name, value in target.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "without-data-source.pt"
            save_native_checkpoint(path, source)
            with self.assertRaisesRegex(ValueError, "missing data source state"):
                load_native_checkpoint(path, target, require_data_source_state=True)
        for name, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_train_requires_stateful_data_source_before_resume(self):
        class StatefulSource:
            def __init__(self, source_fingerprint="dataset-sha256:train-fixture"):
                self.cursor = 0
                self.source_fingerprint = source_fingerprint
                self.reject_validation = False

            def state_dict(self):
                return {
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": self.source_fingerprint,
                    "sampler_fingerprint": "sequential-v1:seed-0",
                    "epoch": 1,
                    "cursor": self.cursor,
                }

            def validate_state_dict(self, state):
                if self.reject_validation:
                    raise ValueError("provider cursor rejected during preflight")

            def load_state_dict(self, state):
                self.cursor = state["cursor"]

        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train-data-source.pt"
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            save_native_checkpoint(
                path, model, optimizer=optimizer,
                training_state={
                    "completed_epochs": 1,
                    "global_step": 0,
                    "history": [],
                    "continual_learning": {"method": "disabled", "strength": 0.0},
                    "training_config": {
                        "learning_rate": 3e-4,
                        "weight_decay": 0.01,
                        "warmup_steps": 0,
                        "gradient_accumulation_steps": 1,
                        "grad_clip_norm": 1.0,
                        "cognitive_state_mode": "pooled",
                    },
                },
                data_source_state={
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": "dataset-sha256:train-fixture",
                    "sampler_fingerprint": "sequential-v1:seed-0",
                    "epoch": 1,
                    "cursor": 2,
                },
            )
            with self.assertRaisesRegex(ValueError, "requires a stateful data source"):
                train_native_transformer(
                    build_model(self.config()), self.batches(),
                    config=NativeTrainingConfig(epochs=1),
                    resume_from=path, require_data_source_state=True,
                )
            source = StatefulSource()
            result = train_native_transformer(
                build_model(self.config()), self.batches(),
                config=NativeTrainingConfig(epochs=1),
                resume_from=path, data_stateful=source,
                require_data_source_state=True,
                require_data_source_preflight=True,
            )
            self.assertTrue(result["data_source_state_restored"])
            self.assertTrue(result["data_source_preflight_performed"])
            self.assertEqual(source.cursor, 2)
            rejected_model = build_model(self.config())
            rejected_before = {
                name: value.detach().clone()
                for name, value in rejected_model.state_dict().items()
            }
            rejected_source = StatefulSource()
            rejected_source.reject_validation = True
            torch.manual_seed(9876)
            rejected_rng = torch.get_rng_state().clone()
            with self.assertRaisesRegex(ValueError, "provider cursor rejected"):
                train_native_transformer(
                    rejected_model, self.batches(),
                    config=NativeTrainingConfig(epochs=1),
                    resume_from=path,
                    data_stateful=rejected_source,
                    require_data_source_state=True,
                    require_data_source_preflight=True,
                )
            for name, value in rejected_model.state_dict().items():
                self.assertTrue(torch.equal(value, rejected_before[name]))
            self.assertEqual(rejected_source.cursor, 0)
            self.assertTrue(torch.equal(torch.get_rng_state(), rejected_rng))
            mismatched_model = build_model(self.config())
            before = {
                name: value.detach().clone()
                for name, value in mismatched_model.state_dict().items()
            }
            with self.assertRaisesRegex(ValueError, "source_fingerprint does not match"):
                train_native_transformer(
                    mismatched_model, self.batches(),
                    config=NativeTrainingConfig(epochs=1),
                    resume_from=path,
                    data_stateful=StatefulSource("dataset-sha256:wrong"),
                    require_data_source_state=True,
                )
            for name, value in mismatched_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]))

    def test_checkpoint_round_trip_restores_model_and_optimizer(self):
        model = build_model(self.config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = self.batches()[0]
        model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model.pt"
            frozen_name = "layers.0.attention.q_proj.weight"
            dict(model.named_parameters())[frozen_name].requires_grad_(False)
            save_native_checkpoint(
                path, model, optimizer=optimizer,
                training_state={
                    "completed_epochs": 2,
                    "global_step": 7,
                    "training_stage": "stage_b",
                    "freeze_policy": {
                        "parent": "trainable",
                        "new_block_upstream": "trainable",
                    },
                },
                tokenizer_metadata={"kind": "byte", "version": 1},
            )
            restored = build_model(self.config())
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            metadata = load_native_checkpoint(path, restored, optimizer=restored_optimizer)
            self.assertEqual(metadata["training_state"]["global_step"], 7)
            self.assertEqual(metadata["tokenizer_metadata"]["kind"], "byte")
            self.assertTrue(metadata["optimizer_state_restored"])
            self.assertTrue(metadata["trainability_state_restored"])
            self.assertEqual(metadata["training_stage"], "stage_b")
            self.assertEqual(metadata["freeze_policy"]["parent"], "trainable")
            self.assertFalse(dict(restored.named_parameters())[frozen_name].requires_grad)
            self.assertFalse(metadata["legacy_lcsi_checkpoint"])
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))

    def test_checkpoint_requires_trainability_state_for_strict_resume(self):
        source = build_model(self.config())
        target = build_model(self.config())
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.add_(0.25)
        before = {
            name: value.detach().clone()
            for name, value in target.state_dict().items()
        }
        target_parameters = dict(target.named_parameters())
        target_parameters["layers.0.attention.q_proj.weight"].requires_grad_(False)
        before_flags = {
            name: parameter.requires_grad
            for name, parameter in target.named_parameters()
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-without-trainability.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload.pop("trainability_state")
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "missing parameter trainability state"):
                load_native_checkpoint(
                    path, target, require_trainability_state=True,
                )
        for name, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))
        self.assertEqual(
            before_flags,
            {name: parameter.requires_grad for name, parameter in target.named_parameters()},
        )

    def test_checkpoint_rejects_trainability_parameter_name_mismatch_before_mutation(self):
        source = build_model(self.config())
        target = build_model(self.config())
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.add_(0.25)
        before = {
            name: value.detach().clone()
            for name, value in target.state_dict().items()
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mismatched-trainability.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            flags = payload["trainability_state"]["parameter_requires_grad"]
            flags.pop(next(iter(flags)))
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "parameter names do not match"):
                load_native_checkpoint(path, target)
        for name, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_legacy_checkpoint_without_trainability_preserves_caller_policy(self):
        source = build_model(self.config())
        target = build_model(self.config())
        target_name = "layers.0.attention.q_proj.weight"
        dict(target.named_parameters())[target_name].requires_grad_(False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-trainability-absent.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload.pop("trainability_state")
            torch.save(payload, path)
            metadata = load_native_checkpoint(path, target)
        self.assertFalse(metadata["trainability_state_restored"])
        self.assertIsNone(metadata["training_stage"])
        self.assertFalse(dict(target.named_parameters())[target_name].requires_grad)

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
            self.assertFalse(metadata["trainability_state_restored"])
            self.assertFalse(metadata["trainability_state_partially_restored"])
            for name, parameter in restored.named_parameters():
                if name not in dict(model.named_parameters()):
                    self.assertTrue(parameter.requires_grad)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            for layer in restored.layers:
                self.assertEqual(float(layer.cognitive_state_gate.detach().item()), 0.0)

    def test_legacy_optimizer_state_is_not_restored_after_lcsi_parameters_are_added(self):
        legacy_model = build_model(self.config())
        legacy_optimizer = torch.optim.AdamW(legacy_model.parameters(), lr=1e-3)
        batch = self.batches()[0]
        legacy_model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
        legacy_optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-with-optimizer.pt"
            save_native_checkpoint(path, legacy_model, optimizer=legacy_optimizer)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("enable_lcsi")
            torch.save(payload, path)

            target = build_model(self.config(enable_lcsi=True))
            fresh_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
            metadata = load_native_checkpoint(path, target, optimizer=fresh_optimizer)
            self.assertTrue(metadata["legacy_lcsi_checkpoint"])
            self.assertFalse(metadata["optimizer_state_restored"])
            self.assertFalse(metadata["trainability_state_restored"])
            self.assertTrue(metadata["trainability_state_partially_restored"])
            self.assertEqual(len(fresh_optimizer.state), 0)
            for key, value in legacy_model.state_dict().items():
                self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_strict_resume_rejects_partial_legacy_lcsi_trainability(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-partial-trainability.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("enable_lcsi")
            torch.save(payload, path)

            target = build_model(self.config(enable_lcsi=True))
            with self.assertRaisesRegex(ValueError, "trainability state is incomplete"):
                load_native_checkpoint(
                    path, target, require_trainability_state=True
                )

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

    def test_legacy_checkpoint_allows_nonparametric_rope_capacity_expansion(self):
        source = build_model(self.config(max_seq_len=16))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-rope-capacity.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("max_position_embeddings", None)
            torch.save(payload, path)

            target = build_model(self.config(
                max_seq_len=16, max_position_embeddings=128,
            ))
            metadata = load_native_checkpoint(path, target)
            self.assertEqual(metadata["schema"], payload["schema"])
            for key, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, target.state_dict()[key]))
    def test_pre_record_encoder_lcsi_checkpoint_loads_with_identity_encoder_defaults(self):
        source = build_model(self.config(enable_lcsi=True))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-lcsi-without-record-encoder.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            removed = {
                key for key in payload["model_state"]
                if key.startswith("cognitive_state_record_mlp.")
                or key.startswith("cognitive_state_record_norm.")
            }
            self.assertTrue(removed)
            for key in removed:
                del payload["model_state"][key]
            torch.save(payload, path)

            restored = build_model(self.config(enable_lcsi=True))
            metadata = load_native_checkpoint(path, restored)
            self.assertTrue(metadata["legacy_lcsi_checkpoint"])
            for key, value in source.state_dict().items():
                if key not in removed:
                    self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            self.assertTrue(all(
                torch.count_nonzero(restored.state_dict()[key]).item() == 0
                for key in removed if key.endswith(".2.weight") or key.endswith(".2.bias")
            ))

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

    def test_legacy_dense_checkpoint_without_moe_fields_loads_as_swiglu(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-dense-no-moe-fields.pt"
            save_native_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            for key in ("enable_lcsi", "ffn_type", "moe_num_experts", "moe_top_k",
                        "moe_aux_loss_coefficient", "moe_max_routed_tokens"):
                payload["model_config"].pop(key, None)
            torch.save(payload, path)
            restored = build_model(self.config())
            load_native_checkpoint(path, restored)
            self.assertEqual(restored.config.ffn_type, "swiglu")
            self.assertTrue(all(torch.equal(value, restored.state_dict()[key])
                                for key, value in model.state_dict().items()))

    def test_dense_checkpoint_cannot_load_into_moe_architecture(self):
        dense = build_model(self.config())
        moe = build_model(self.config(ffn_type="moe", moe_num_experts=3, moe_top_k=1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense.pt"
            save_native_checkpoint(path, dense)
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_native_checkpoint(path, moe)

    def test_native_moe_training_reports_language_and_router_losses(self):
        model = build_model(self.config(ffn_type="moe", moe_num_experts=3, moe_top_k=1))
        with tempfile.TemporaryDirectory() as directory:
            result = train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=29),
                checkpoint_path=Path(directory) / "moe-trained.pt",
            )
            record = result["history"][-1]
            self.assertIn("language_model_loss", record)
            self.assertIn("moe_aux_loss", record)
            self.assertGreaterEqual(record["moe_aux_loss"], 0.0)
            self.assertGreater(record["train_loss"], 0.0)
            restored = build_model(self.config(ffn_type="moe", moe_num_experts=3, moe_top_k=1))
            load_native_checkpoint(Path(directory) / "moe-trained.pt", restored)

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

    def test_training_batch_rejects_lcsi_mode_without_state_vectors(self):
        model = build_model(self.config(enable_lcsi=True))
        batch = {
            "input_ids": torch.tensor([[1, 10, 11]]),
            "cognitive_state_mode": "cross_attention",
        }
        with self.assertRaisesRegex(ValueError, "cognitive state inputs"):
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

    def test_moe_evaluation_reports_language_loss_separately_from_auxiliary_objective(self):
        model = build_model(self.config(ffn_type="moe", moe_aux_loss_coefficient=0.2))
        batch = {**self.batches()[0], "labels": self.batches()[0]["input_ids"]}
        model.eval()
        with torch.no_grad():
            expected = model(**batch)
        report = evaluate_native_transformer(model, [batch])
        self.assertAlmostEqual(report["loss"], float(expected["language_model_loss"].item()), places=6)
        self.assertAlmostEqual(report["objective_loss"], float(expected["loss"].item()), places=6)
        self.assertAlmostEqual(report["moe_aux_loss"], float(expected["moe_aux_loss"].item()), places=6)
        self.assertGreater(report["objective_loss"], report["loss"])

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
            optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
            before_parameters = {
                name: value.detach().clone()
                for name, value in resumed.state_dict().items()
            }
            torch.manual_seed(4321)
            rng_before = torch.get_rng_state().clone()
            with self.assertRaisesRegex(ValueError, "corpus"):
                train_native_transformer(
                    resumed, self.batches(),
                    config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=3),
                    resume_from=path,
                    optimizer=optimizer,
                    tokenizer_metadata={"corpus_fingerprint": "changed"},
                )
            for name, value in resumed.state_dict().items():
                self.assertTrue(torch.equal(value, before_parameters[name]))
            self.assertEqual(len(optimizer.state), 0)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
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

    def test_cuda_rng_resume_mismatch_rejects_before_mutating_live_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cuda-rng-state.pt"
            source_model = build_model(self.config())
            save_native_checkpoint(
                path,
                source_model,
                runtime_state={
                    "schema": "adgi-runtime-state-v1",
                    "torch_cpu_rng_state": torch.get_rng_state().clone(),
                    "torch_cuda_rng_states": [torch.zeros(16, dtype=torch.uint8)],
                },
            )
            target_model = build_model(self.config())
            target_optimizer = torch.optim.AdamW(target_model.parameters(), lr=3e-4)
            before_parameters = {
                name: value.detach().clone()
                for name, value in target_model.state_dict().items()
            }
            torch.manual_seed(13579)
            rng_before = torch.get_rng_state().clone()
            with patch("adgi.native_training.torch.cuda.is_available", return_value=False):
                with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                    load_native_checkpoint(path, target_model, optimizer=target_optimizer)
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before_parameters[name]))
            self.assertEqual(len(target_optimizer.state), 0)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_schedule_mismatch_rejects_resume_without_mutating_live_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schedule-mismatch.pt"
            source_model = build_model(self.config())
            source_optimizer = torch.optim.AdamW(source_model.parameters(), lr=1e-3)
            train_native_transformer(
                source_model,
                self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=29),
                optimizer=source_optimizer,
                checkpoint_path=path,
            )

            target_model = build_model(self.config())
            target_optimizer = torch.optim.AdamW(target_model.parameters(), lr=5e-3)
            before_parameters = {
                name: value.detach().clone()
                for name, value in target_model.state_dict().items()
            }
            torch.manual_seed(24680)
            rng_before = torch.get_rng_state().clone()

            with self.assertRaisesRegex(ValueError, "checkpoint learning_rate"):
                train_native_transformer(
                    target_model,
                    self.batches(),
                    config=NativeTrainingConfig(epochs=1, learning_rate=5e-3, seed=29),
                    resume_from=path,
                    optimizer=target_optimizer,
                )

            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before_parameters[name]))
            self.assertEqual(target_optimizer.param_groups[0]["lr"], 5e-3)
            self.assertEqual(len(target_optimizer.state), 0)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_resume_rejects_missing_training_schedule_metadata_before_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-without-schedule.pt"
            source_model = build_model(self.config())
            save_native_checkpoint(
                path,
                source_model,
                training_state={"completed_epochs": 1, "global_step": 2},
            )
            target_model = build_model(self.config())
            before = {
                name: value.detach().clone()
                for name, value in target_model.state_dict().items()
            }
            expected_schedule = {
                "learning_rate": 3e-4,
                "weight_decay": 0.01,
                "warmup_steps": 0,
                "gradient_accumulation_steps": 1,
                "grad_clip_norm": 1.0,
            }
            with self.assertRaisesRegex(ValueError, "missing learning_rate"):
                load_native_checkpoint(
                    path,
                    target_model,
                    expected_training_config=expected_schedule,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]))

    def test_non_finite_training_metadata_is_rejected(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "non-finite"):
                save_native_checkpoint(
                    Path(directory) / "bad.pt", model,
                    training_state={"loss": float("nan")},
                )


    def test_lora_adapters_bind_to_verified_base_checkpoint_and_round_trip(self):
        from adgi.native_parameter_efficient import (
            inject_lora_adapters, load_lora_adapter, save_lora_adapter,
        )
        with tempfile.TemporaryDirectory() as directory:
            base_path = Path(directory) / "base.pt"
            adapter_path = Path(directory) / "adapter.pt"
            provenance = {
                "seed": 17, "optimizer": "AdamW",
                "dataset_sha256": "b" * 64, "code_revision": "test-revision",
                "training_steps": 1,
            }
            base_model = build_model(self.config())
            save_native_checkpoint(base_path, base_model)
            reference = build_model(self.config())
            load_native_checkpoint(base_path, reference)
            batch = self.batches()[0]
            reference.eval()
            with torch.no_grad():
                reference_logits = reference(**batch)["logits"]

            model = build_model(self.config())
            load_native_checkpoint(base_path, model)
            summary = inject_lora_adapters(
                model, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
            )
            model.eval()
            with torch.no_grad():
                initial_logits = model(**batch)["logits"]
            self.assertTrue(torch.allclose(reference_logits, initial_logits, atol=1e-7, rtol=1e-6))
            self.assertGreater(summary["trainable_parameters"], 0)
            frozen_before = {
                name: value.detach().clone()
                for name, value in model.named_parameters() if not value.requires_grad
            }
            trainable_before = {
                name: value.detach().clone()
                for name, value in model.named_parameters() if value.requires_grad
            }
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=1e-2,
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
            optimizer.step()
            updated_parameters = dict(model.named_parameters())
            self.assertTrue(any(
                not torch.equal(before, updated_parameters[name])
                for name, before in trainable_before.items()
            ))
            self.assertTrue(all(
                torch.equal(before, updated_parameters[name])
                for name, before in frozen_before.items()
            ))
            save_lora_adapter(
                adapter_path, model, base_checkpoint_path=base_path,
                model_config=self.config().to_dict(),
                tokenizer_metadata={"tokenizer": "byte-v1"},
                training_provenance=provenance,
            )

            restored = build_model(self.config())
            load_native_checkpoint(base_path, restored)
            inject_lora_adapters(
                restored, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
            )
            load_lora_adapter(
                adapter_path, restored, base_checkpoint_path=base_path,
                expected_model_config=self.config().to_dict(),
                expected_tokenizer_metadata={"tokenizer": "byte-v1"},
            )
            original_modules = {
                name: module for name, module in model.named_modules()
                if hasattr(module, "lora_A")
            }
            restored_modules = {
                name: module for name, module in restored.named_modules()
                if hasattr(module, "lora_A")
            }
            self.assertEqual(set(original_modules), set(restored_modules))
            for name in original_modules:
                self.assertTrue(torch.equal(
                    original_modules[name].lora_A, restored_modules[name].lora_A
                ))
                self.assertTrue(torch.equal(
                    original_modules[name].lora_B, restored_modules[name].lora_B
                ))

            wrong_base = build_model(self.config())
            with torch.no_grad():
                wrong_base.token_embedding.weight[0, 0].add_(0.5)
            wrong_path = Path(directory) / "wrong-base.pt"
            save_native_checkpoint(wrong_path, wrong_base)
            inject_lora_adapters(
                wrong_base, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_lora_adapter(
                    adapter_path, wrong_base, base_checkpoint_path=wrong_path,
                    expected_model_config=self.config().to_dict(),
                    expected_tokenizer_metadata={"tokenizer": "byte-v1"},
                )

    def test_lora_adapter_load_is_atomic_for_invalid_later_entry(self):
        from adgi.native_parameter_efficient import (
            inject_lora_adapters, load_lora_adapter, save_lora_adapter,
        )
        with tempfile.TemporaryDirectory() as directory:
            base_path = Path(directory) / "base.pt"
            adapter_path = Path(directory) / "adapter.pt"
            provenance = {
                "seed": 19, "optimizer": "AdamW",
                "dataset_sha256": "c" * 64, "code_revision": "test-revision",
                "training_steps": 2,
            }
            base = build_model(self.config())
            save_native_checkpoint(base_path, base)
            model = build_model(self.config())
            load_native_checkpoint(base_path, model)
            inject_lora_adapters(
                model, rank=2, alpha=4.0,
                target_suffixes=("attention.q_proj", "attention.v_proj"),
            )
            save_lora_adapter(
                adapter_path, model, base_checkpoint_path=base_path,
                model_config=self.config().to_dict(), tokenizer_metadata={},
                training_provenance=provenance,
            )
            payload = torch.load(adapter_path, weights_only=True)
            names = sorted(payload["adapters"])
            payload["adapters"][names[0]]["A"].fill_(0.25)
            payload["adapters"][names[1]]["B"].fill_(float("nan"))
            torch.save(payload, adapter_path)

            target = build_model(self.config())
            load_native_checkpoint(base_path, target)
            inject_lora_adapters(
                target, rank=2, alpha=4.0,
                target_suffixes=("attention.q_proj", "attention.v_proj"),
            )
            first = dict(target.named_modules())[names[0]]
            before = first.lora_A.detach().clone()
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_lora_adapter(
                    adapter_path, target, base_checkpoint_path=base_path,
                    expected_model_config=self.config().to_dict(),
                    expected_tokenizer_metadata={},
                )
            self.assertTrue(torch.equal(before, first.lora_A))

    def test_lcsi_trainability_can_include_lora_without_unfreezing_dense_backbone(self):
        from adgi.native_parameter_efficient import inject_lora_adapters
        model = build_model(self.config(enable_lcsi=True))
        inject_lora_adapters(
            model, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
        )
        report = configure_native_lcsi_trainability(model, train_lora_adapters=True)
        self.assertGreater(report["reader_parameters"], 0)
        self.assertGreater(report["lora_adapter_parameters"], 0)
        for name, parameter in model.named_parameters():
            if name.endswith(".lora_A") or name.endswith(".lora_B"):
                self.assertTrue(parameter.requires_grad)
            elif (".cognitive_state_" in name or name.startswith("cognitive_state_record_")):
                self.assertTrue(parameter.requires_grad)
            else:
                self.assertFalse(parameter.requires_grad)

    def test_lcsi_lora_and_moe_trainability_is_explicit_and_disjoint(self):
        from adgi.native_parameter_efficient import inject_lora_adapters
        config = self.config(
            enable_lcsi=True, ffn_type="moe", moe_num_experts=2, moe_top_k=1,
        )
        model = build_model(config)
        inject_lora_adapters(
            model, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
        )
        report = configure_native_lcsi_trainability(
            model, train_lora_adapters=True, train_moe_parameters=True,
        )
        self.assertGreater(report["reader_parameters"], 0)
        self.assertGreater(report["lora_adapter_parameters"], 0)
        self.assertGreater(report["moe_parameters"], 0)
        for name, parameter in model.named_parameters():
            is_reader = ".cognitive_state_" in name or name.startswith("cognitive_state_record_")
            is_lora = name.endswith(".lora_A") or name.endswith(".lora_B")
            is_moe = ".feed_forward.router." in name or ".feed_forward.experts." in name
            self.assertEqual(parameter.requires_grad, is_reader or is_lora or is_moe, name)

    def test_ewc_fisher_anchor_penalty_and_gradient(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher, ewc_penalty
        model = build_model(self.config())
        fisher = estimate_diagonal_fisher(model, self.batches(), max_batches=1)
        self.assertEqual(fisher["batch_count"], 1)
        self.assertEqual(fisher["example_count"], 1)
        self.assertEqual(fisher["fisher_objective"], "language_model_loss")
        state = build_ewc_state(model, fisher)
        self.assertEqual(state["anchor_sha256"], fisher["parameter_snapshot_sha256"])
        self.assertAlmostEqual(float(ewc_penalty(model, state).item()), 0.0, places=7)
        with torch.no_grad():
            next(model.parameters()).add_(0.01)
        penalty = ewc_penalty(model, state, strength=2.0)
        self.assertGreater(float(penalty.item()), 0.0)
        model.zero_grad(set_to_none=True)
        penalty.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all().item()
                            for p in model.parameters()))

    def test_ewc_rejects_fisher_from_different_parameter_snapshot(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        model = build_model(self.config())
        fisher = estimate_diagonal_fisher(model, self.batches(), max_batches=1)
        with torch.no_grad():
            next(model.parameters()).add_(0.001)
        with self.assertRaisesRegex(ValueError, "different parameter snapshot"):
            build_ewc_state(model, fisher)

    def test_native_training_accepts_opt_in_ewc_state_and_logs_components(self):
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
        self.assertIn("moe_aux_loss", result["history"][-1])
        self.assertIn("ewc_penalty", result["history"][-1])

    def test_moe_and_ewc_training_loss_components_are_additive_and_separately_logged(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher

        torch.manual_seed(97)
        config = self.config(ffn_type="moe", moe_num_experts=3, moe_top_k=2)
        model = build_model(config)
        batch = {"input_ids": torch.tensor([[1, 10, 11, 12, 13]])}
        fisher = estimate_diagonal_fisher(model, [batch], max_batches=1)
        self.assertEqual(fisher["fisher_objective"], "language_model_loss")
        state = build_ewc_state(model, fisher)
        named_parameters = dict(model.named_parameters())
        penalized_name = next(
            name for name, importance in state["fisher"].items()
            if torch.count_nonzero(importance).item() > 0
        )
        with torch.no_grad():
            named_parameters[penalized_name].add_(0.01)

        result = train_native_transformer(
            model, [batch],
            config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=97),
            ewc_state=state,
            ewc_strength=0.2,
        )
        record = result["history"][-1]
        self.assertGreaterEqual(record["moe_aux_loss"], 0.0)
        self.assertGreater(record["ewc_penalty"], 0.0)
        self.assertAlmostEqual(
            record["train_loss"],
            record["language_model_loss"] + record["moe_aux_loss"] + record["ewc_penalty"],
            places=5,
        )

    def test_ewc_checkpoint_resume_preserves_adapter_only_lcsi_parameter_scope(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher

        torch.manual_seed(83)
        config = self.config(enable_lcsi=True)
        model = build_model(config)
        policy = configure_native_lcsi_trainability(model)
        self.assertGreater(policy["reader_parameters"], 0)
        batch = {
            "input_ids": torch.tensor([[1, 10, 11, 12, 13]]),
            "cognitive_state_vectors": torch.randn(1, 3, config.d_model),
            "cognitive_state_mask": torch.tensor([[True, True, False]]),
            "cognitive_state_mode": "pooled",
        }
        fisher = estimate_diagonal_fisher(model, [batch], max_batches=1)
        state = build_ewc_state(model, fisher)
        self.assertTrue(all(
            name.startswith("layers.")
            or name.startswith("cognitive_state_record_")
            for name in state["fisher"]
        ))
        self.assertTrue(all("cognitive_state_" in name for name in state["fisher"]))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "lcsi-ewc-resume.pt"
            first = train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=1e-3, seed=83,
                    cognitive_state_mode="pooled",
                ),
                checkpoint_path=checkpoint,
                ewc_state=state,
                ewc_strength=0.1,
            )
            self.assertEqual(first["global_step"], 1)

            resumed = build_model(config)
            resumed_policy = configure_native_lcsi_trainability(resumed)
            self.assertEqual(
                resumed_policy["reader_parameter_names"],
                policy["reader_parameter_names"],
            )
            second = train_native_transformer(
                resumed, [batch],
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=1e-3, seed=83,
                    cognitive_state_mode="pooled",
                ),
                checkpoint_path=checkpoint,
                resume_from=checkpoint,
                ewc_strength=0.1,
            )
            self.assertEqual(second["global_step"], 2)
            self.assertEqual(second["history"][-1]["epoch"], 2)
            self.assertGreaterEqual(second["history"][-1]["ewc_penalty"], 0.0)

    def test_ewc_state_is_persisted_and_restored_on_resume(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ewc-resume.pt"
            model = build_model(self.config())
            state = build_ewc_state(model, estimate_diagonal_fisher(model, self.batches(), max_batches=1))
            train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3),
                checkpoint_path=path, ewc_state=state, ewc_strength=0.2,
            )
            restored = build_model(self.config())
            result = train_native_transformer(
                restored, self.batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3),
                resume_from=path, checkpoint_path=path, ewc_strength=0.2,
            )
            self.assertEqual(result["completed_epochs"], 2)
            self.assertEqual(result["history"][-1]["epoch"], 2)

    def test_missing_cognitive_mode_metadata_only_allows_legacy_pooled_expectation(self):
        config = self.config(enable_lcsi=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-mode-metadata.pt"
            save_native_checkpoint(path, build_model(config), training_state={})
            with self.assertRaisesRegex(ValueError, "missing training_config.cognitive_state_mode"):
                load_native_checkpoint(
                    path, build_model(config), expected_cognitive_state_mode="pooled",
                )
            pooled = load_native_checkpoint(
                path, build_model(config), expected_cognitive_state_mode="pooled",
                allow_legacy_pooled_mode=True,
            )
            self.assertTrue(pooled["legacy_lcsi_checkpoint"] is False)
            with self.assertRaisesRegex(ValueError, "cognitive_state_mode"):
                load_native_checkpoint(
                    path, build_model(config), expected_cognitive_state_mode="cross_attention",
                )

    def test_expected_ewc_state_rejects_checkpoint_without_consolidation_state_atomically(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        config = self.config()
        source = build_model(config)
        expected = build_ewc_state(
            source, estimate_diagonal_fisher(source, self.batches(), max_batches=1),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing-ewc-state.pt"
            save_native_checkpoint(path, source, training_state={})
            target = build_model(config)
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "missing EWC consolidation state"):
                load_native_checkpoint(path, target, expected_ewc_state=expected)
            self.assertTrue(all(
                torch.equal(value, target.state_dict()[name])
                for name, value in before.items()
            ))

    def test_ewc_training_metadata_does_not_block_inference_checkpoint_load(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        config = self.config(enable_lcsi=True)
        trained = build_model(config)
        configure_native_lcsi_trainability(trained)
        batch = {
            "input_ids": torch.tensor([[1, 10, 11, 12]]),
            "cognitive_state_vectors": torch.randn(1, 2, config.d_model),
            "cognitive_state_mask": torch.ones(1, 2, dtype=torch.bool),
        }
        state = build_ewc_state(trained, estimate_diagonal_fisher(trained, [batch], max_batches=1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ewc-inference.pt"
            train_native_transformer(
                trained, [batch],
                config=NativeTrainingConfig(epochs=1),
                checkpoint_path=path, ewc_state=state, ewc_strength=0.1,
            )
            inference_model = build_model(config)
            loaded = load_native_checkpoint(path, inference_model)
            self.assertIsNotNone(loaded["continual_learning_state"])
            self.assertTrue(all(parameter.requires_grad for parameter in inference_model.parameters()))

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

    def test_ewc_checkpoint_shape_and_identity_fail_before_model_mutation(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ewc-identity.pt"
            source = build_model(self.config())
            state = build_ewc_state(source, estimate_diagonal_fisher(source, self.batches(), max_batches=1))
            train_native_transformer(
                source, self.batches(), config=NativeTrainingConfig(epochs=1),
                checkpoint_path=path, ewc_state=state, ewc_strength=0.1,
            )
            wrong = {
                "schema": state["schema"],
                "fisher": {k: v.clone() for k, v in state["fisher"].items()},
                "anchor": {k: v.clone() for k, v in state["anchor"].items()},
                "anchor_batch_count": state["anchor_batch_count"],
                "anchor_sha256": state["anchor_sha256"],
            }
            first_key = next(iter(wrong["fisher"]))
            wrong["fisher"][first_key].view(-1)[0] += 1
            target = build_model(self.config())
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
                train_native_transformer(
                    target, self.batches(), config=NativeTrainingConfig(epochs=1),
                    resume_from=path, ewc_state=wrong, ewc_strength=0.1,
                )
            self.assertTrue(all(torch.equal(value, target.state_dict()[name])
                                for name, value in before.items()))

    def test_native_training_rejects_ewc_strength_without_state(self):
        model = build_model(self.config())
        with self.assertRaisesRegex(ValueError, "ewc_state is required"):
            train_native_transformer(
                model, self.batches(), config=NativeTrainingConfig(epochs=1),
                ewc_strength=0.1,
            )

    def test_lcsi_moe_lora_ewc_and_approved_replay_resume_as_one_run(self):
        from adgi.native_continual_learning import build_ewc_state, estimate_diagonal_fisher
        from adgi.native_parameter_efficient import inject_lora_adapters
        from adgi.native_replay import ApprovedReplayBuffer

        config = self.config(
            enable_lcsi=True, ffn_type="moe", moe_num_experts=2, moe_top_k=1,
        )
        model = build_model(config)
        inject_lora_adapters(
            model, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
        )
        trainability = configure_native_lcsi_trainability(
            model, train_lora_adapters=True, train_moe_parameters=True,
        )
        self.assertGreater(trainability["reader_parameters"], 0)
        self.assertGreater(trainability["lora_adapter_parameters"], 0)
        self.assertGreater(trainability["moe_parameters"], 0)

        replay_example = {
            "input_ids": torch.tensor([1, 20, 21, 22]),
            "attention_mask": torch.ones(4, dtype=torch.long),
            "cognitive_state_input_ids": torch.tensor([[1, 10, 11], [1, 12, 13]]),
            "cognitive_state_type_ids": torch.tensor([[0, 1, 1], [0, 2, 2]]),
            "cognitive_state_attention_mask": torch.ones(2, 3, dtype=torch.long),
            "cognitive_state_mode": "cross_attention",
        }
        provenance = {
            "approval_id": "approval-lcsi-moe-run",
            "source_id": "source-dialogue-001",
            "source_dataset_sha256": "a" * 64,
            "task_family": "multi_turn_dialogue",
            "source_split": "train",
            "training_eligible": True,
        }
        replay = ApprovedReplayBuffer(max_examples=8, max_tokens=64)
        self.assertTrue(replay.add(replay_example, provenance=provenance)["accepted"])
        replay_batch = {key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
                        for key, value in replay_example.items()}
        fisher = estimate_diagonal_fisher(model, [replay_batch], max_batches=1)
        state = build_ewc_state(model, fisher)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "composite-native-core.pt"
            first = train_native_transformer(
                model, self.batches(),
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=1e-3, seed=103,
                    cognitive_state_mode="cross_attention",
                ),
                checkpoint_path=checkpoint,
                ewc_state=state,
                ewc_strength=0.05,
                replay_buffer=replay,
                replay_count=1,
                replay_seed=41,
            )
            record = first["history"][-1]
            self.assertEqual(record["current_batch_count"], 2)
            self.assertEqual(record["replay_batch_count"], 1)
            self.assertGreaterEqual(record["moe_aux_loss"], 0.0)
            self.assertGreaterEqual(record["ewc_penalty"], 0.0)

            payload = torch.load(checkpoint, weights_only=True)
            self.assertIsNotNone(payload["continual_learning_state"])
            self.assertEqual(payload["training_state"]["replay"]["epoch_cursor"], 1)
            self.assertEqual(len(payload["replay_buffer_state"]["items"]), 1)

            resumed = build_model(config)
            inject_lora_adapters(
                resumed, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
            )
            configure_native_lcsi_trainability(
                resumed, train_lora_adapters=True, train_moe_parameters=True,
            )
            restored_replay = ApprovedReplayBuffer(max_examples=8, max_tokens=64)
            second = train_native_transformer(
                resumed, self.batches(),
                config=NativeTrainingConfig(
                    epochs=1, learning_rate=1e-3, seed=103,
                    cognitive_state_mode="cross_attention",
                ),
                resume_from=checkpoint,
                checkpoint_path=checkpoint,
                ewc_strength=0.05,
                replay_buffer=restored_replay,
                replay_count=1,
                replay_seed=41,
            )
            self.assertEqual(second["completed_epochs"], 2)
            self.assertEqual(second["history"][-1]["replay_batch_count"], 1)
            self.assertEqual(len(restored_replay), 1)
            resumed_payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(resumed_payload["training_state"]["replay"]["epoch_cursor"], 2)

            wrong_resume = build_model(config)
            inject_lora_adapters(
                wrong_resume, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
            )
            configure_native_lcsi_trainability(
                wrong_resume, train_lora_adapters=True, train_moe_parameters=True,
            )
            before = {name: value.detach().clone() for name, value in wrong_resume.state_dict().items()}
            empty_buffer = ApprovedReplayBuffer(max_examples=8, max_tokens=64)
            with self.assertRaisesRegex(ValueError, "replay seed"):
                train_native_transformer(
                    wrong_resume, self.batches(),
                    config=NativeTrainingConfig(
                        epochs=1, learning_rate=1e-3, seed=103,
                        cognitive_state_mode="cross_attention",
                    ),
                    resume_from=checkpoint,
                    ewc_strength=0.05,
                    replay_buffer=empty_buffer,
                    replay_count=1,
                    replay_seed=42,
                )
            self.assertEqual(len(empty_buffer), 0)
            self.assertTrue(all(torch.equal(value, wrong_resume.state_dict()[name])
                                for name, value in before.items()))

    def test_prepare_batch_requires_state_inputs_when_mode_is_declared(self):
        from adgi.native_training import _prepare_batch
        with self.assertRaisesRegex(ValueError, "typed records or pre-encoded vectors"):
            _prepare_batch({
                "input_ids": torch.tensor([[1, 2, 3]]),
                "cognitive_state_mode": "cross_attention",
            }, torch.device("cpu"))
        prepared = _prepare_batch({
            "input_ids": torch.tensor([[1, 2, 3]]),
            "cognitive_state_input_ids": torch.tensor([[[1, 4]]]),
            "cognitive_state_type_ids": torch.tensor([[[0, 1]]]),
            "cognitive_state_attention_mask": torch.ones(1, 1, 2, dtype=torch.long),
            "cognitive_state_mode": "cross_attention",
        }, torch.device("cpu"))
        self.assertEqual(prepared["cognitive_state_mode"], "cross_attention")

    def test_native_training_reader_mode_is_checkpointed_and_enforced(self):
        model = build_model(self.config(enable_lcsi=True))
        batch = {
            "input_ids": torch.tensor([[1, 10, 11]]),
            "cognitive_state_vectors": torch.randn(1, 2, self.config().d_model),
            "cognitive_state_mode": "cross_attention",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lcsi-mode.pt"
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(epochs=1, cognitive_state_mode="cross_attention"),
                checkpoint_path=path,
            )
            target = build_model(self.config(enable_lcsi=True))
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "cognitive_state_mode"):
                train_native_transformer(
                    target, [batch],
                    config=NativeTrainingConfig(epochs=1, cognitive_state_mode="pooled"),
                    resume_from=path,
                )
            self.assertTrue(all(torch.equal(value, target.state_dict()[name])
                                for name, value in before.items()))

    def test_resume_batch_factory_uses_restored_data_provider_cursor(self):
        class Provider:
            def __init__(self):
                self.cursor = 0
                self.source_fingerprint = "factory-source-v1"
                self.sampler_fingerprint = "factory-sampler-v1"

            def state_dict(self):
                return {
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": self.source_fingerprint,
                    "sampler_fingerprint": self.sampler_fingerprint,
                    "epoch": 0,
                    "cursor": self.cursor,
                }

            def validate_state_dict(self, state):
                if state["source_fingerprint"] != self.source_fingerprint:
                    raise ValueError("source fingerprint mismatch")
                if state["sampler_fingerprint"] != self.sampler_fingerprint:
                    raise ValueError("sampler fingerprint mismatch")

            def load_state_dict(self, state):
                self.validate_state_dict(state)
                self.cursor = state["cursor"]

        def factory(provider, observed):
            observed.append(provider.cursor)
            start = provider.cursor
            provider.cursor += 2
            return (
                {"input_ids": torch.tensor([[1, 10 + start, 11 + start, 12 + start]])}
                for _ in range(2)
            )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "provider-factory.pt"
            first_provider = Provider()
            first_observed = []
            first_model = build_model(self.config())
            train_native_transformer(
                first_model,
                None,
                train_batch_factory=lambda provider: factory(provider, first_observed),
                data_stateful=first_provider,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=2, seed=91),
                checkpoint_path=checkpoint,
            )
            self.assertEqual(first_observed, [0, 2])
            self.assertEqual(first_provider.cursor, 4)

            resumed_provider = Provider()
            resumed_observed = []
            resumed_model = build_model(self.config())
            result = train_native_transformer(
                resumed_model,
                None,
                train_batch_factory=lambda provider: factory(provider, resumed_observed),
                data_stateful=resumed_provider,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=1, seed=91),
                resume_from=checkpoint,
                checkpoint_path=checkpoint,
            )
            self.assertTrue(result["data_source_state_restored"])
            self.assertTrue(result["data_source_preflight_performed"])
            self.assertEqual(resumed_observed, [4])
            self.assertEqual(resumed_provider.cursor, 6)
            self.assertEqual(result["history"][-1]["current_batch_count"], 2)

    def test_epoch_auxiliary_loss_metrics_use_valid_target_token_weighting(self):
        class UnequalAuxiliaryLossModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.5))

            def forward(self, input_ids, labels=None, attention_mask=None):
                target_tokens = int(input_ids[0, 1].item())
                auxiliary = input_ids[0, 0].to(dtype=self.weight.dtype)
                language_model_loss = self.weight.square()
                return {
                    "loss": language_model_loss + auxiliary,
                    "language_model_loss": language_model_loss,
                    "moe_aux_loss": auxiliary,
                    "loss_token_count": target_tokens,
                }

        model = UnequalAuxiliaryLossModel()
        batches = [
            {"input_ids": torch.tensor([[10, 1]])},
            {"input_ids": torch.tensor([[0, 9]])},
        ]
        result = train_native_transformer(
            model, batches,
            config=NativeTrainingConfig(
                epochs=1, learning_rate=1e-3, weight_decay=0.0,
                gradient_accumulation_steps=2, seed=127,
            ),
        )
        record = result["history"][-1]
        # (10 * 1 + 0 * 9) / (1 + 9) = 1.0; an unweighted
        # per-batch mean would incorrectly report 5.0.
        self.assertAlmostEqual(record["moe_aux_loss"], 1.0, places=6)
        self.assertAlmostEqual(record["ewc_penalty"], 0.0, places=6)

    def test_gradient_accumulation_weights_batches_by_valid_target_token_count(self):
        class UnequalTargetModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))

            def forward(self, input_ids, labels=None, attention_mask=None):
                target = input_ids[0, 0].to(dtype=self.weight.dtype)
                target_count = int(input_ids[0, 1].item())
                loss = (self.weight - target).square()
                return {
                    "loss": loss,
                    "language_model_loss": loss,
                    "loss_token_count": target_count,
                }

        model = UnequalTargetModel()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.1, betas=(0.0, 0.0),
            eps=1e-8, weight_decay=0.0,
        )
        batches = [
            {"input_ids": torch.tensor([[1, 1]])},
            {"input_ids": torch.tensor([[-1, 9]])},
        ]
        train_native_transformer(
            model, batches, optimizer=optimizer,
            config=NativeTrainingConfig(
                epochs=1, learning_rate=0.1, weight_decay=0.0,
                gradient_accumulation_steps=2, grad_clip_norm=100.0, seed=109,
            ),
        )
        # Per-batch mean gradients are -2 and +2. Token weighting (1 vs 9)
        # gives +1.6, whereas incorrectly averaging batches gives zero.
        self.assertLess(float(model.weight.detach().item()), -0.099)

    def test_non_finite_gradients_are_rejected_in_both_optimizer_step_paths(self):
        class NonFiniteGradientModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))

            def forward(self, input_ids, labels=None, attention_mask=None):
                loss = self.weight.sqrt()
                return {
                    "loss": loss,
                    "language_model_loss": loss,
                    "loss_token_count": 1,
                }

        batch = {"input_ids": torch.tensor([[1, 2]])}
        for accumulation_steps in (1, 2):
            model = NonFiniteGradientModel()
            before = model.weight.detach().clone()
            with self.subTest(accumulation_steps=accumulation_steps):
                with self.assertRaisesRegex(FloatingPointError, "non-finite gradient"):
                    train_native_transformer(
                        model,
                        [batch],
                        config=NativeTrainingConfig(
                            epochs=1,
                            gradient_accumulation_steps=accumulation_steps,
                            seed=101,
                        ),
                    )
                self.assertTrue(torch.equal(model.weight.detach(), before))

    def test_max_steps_is_honored_when_epoch_ends_with_partial_accumulation(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "max-steps-partial.pt"
            result = train_native_transformer(
                model,
                [self.batches()[0]],
                config=NativeTrainingConfig(
                    epochs=3,
                    gradient_accumulation_steps=2,
                    max_steps=1,
                    seed=103,
                ),
                checkpoint_path=checkpoint,
            )
            self.assertEqual(result["global_step"], 1)
            self.assertEqual(result["completed_epochs"], 1)
            self.assertTrue(result["stopped_at_max_steps"])
            self.assertFalse(result["checkpoint_may_be_stale"])
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["training_state"]["completed_epochs"], 1)
            self.assertEqual(payload["training_state"]["global_step"], 1)

    def test_resume_at_global_max_steps_does_not_take_an_extra_step(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "max-steps-resume.pt"
            config = NativeTrainingConfig(
                epochs=1, gradient_accumulation_steps=2, max_steps=1, seed=107,
            )
            first_model = build_model(self.config())
            first = train_native_transformer(
                first_model, [self.batches()[0]],
                config=config, checkpoint_path=checkpoint,
            )
            self.assertEqual(first["global_step"], 1)
            self.assertEqual(first["completed_epochs"], 1)
            self.assertTrue(first["stopped_at_max_steps"])

            resumed_model = build_model(self.config())
            resumed = train_native_transformer(
                resumed_model, [self.batches()[0]],
                config=config, resume_from=checkpoint,
            )
            self.assertEqual(resumed["global_step"], 1)
            self.assertEqual(resumed["completed_epochs"], 1)
            self.assertTrue(resumed["stopped_at_max_steps"])

    def test_stateful_source_checkpoints_when_max_steps_hits_final_full_accumulation_batch(self):
        class Provider:
            def __init__(self, batches):
                self.batches = batches
                self.epoch = 0
                self.cursor = 0
                self.active = False
                self.source_fingerprint = "max-steps-final-batch-source"
                self.sampler_fingerprint = "max-steps-final-batch-sampler"

            def iter_batches(self):
                if self.active or self.cursor != 0:
                    raise RuntimeError("provider is not at an epoch boundary")
                self.active = True
                completed = False
                try:
                    for batch in self.batches:
                        self.cursor += 1
                        yield batch
                    completed = True
                finally:
                    self.active = False
                    if completed:
                        self.epoch += 1
                        self.cursor = 0

            def state_dict(self):
                if self.active or self.cursor != 0:
                    raise RuntimeError("provider snapshot requires an epoch boundary")
                return {
                    "schema": "adgi-data-source-state-v1",
                    "source_fingerprint": self.source_fingerprint,
                    "sampler_fingerprint": self.sampler_fingerprint,
                    "epoch": self.epoch,
                    "cursor": 0,
                }

            def validate_state_dict(self, state):
                if state["source_fingerprint"] != self.source_fingerprint:
                    raise ValueError("source fingerprint mismatch")
                if state["sampler_fingerprint"] != self.sampler_fingerprint:
                    raise ValueError("sampler fingerprint mismatch")
                if state["cursor"] != 0:
                    raise ValueError("provider restore requires cursor zero")

            def load_state_dict(self, state):
                self.validate_state_dict(state)
                self.epoch = state["epoch"]
                self.cursor = state["cursor"]

        provider = Provider(self.batches())
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "final-full-batch.pt"
            result = train_native_transformer(
                model,
                None,
                train_batch_factory=lambda source: source.iter_batches(),
                data_stateful=provider,
                require_data_source_state=True,
                config=NativeTrainingConfig(epochs=3, max_steps=2, seed=109),
                checkpoint_path=checkpoint,
            )
            self.assertEqual(result["global_step"], 2)
            self.assertEqual(result["completed_epochs"], 1)
            self.assertTrue(result["stopped_at_max_steps"])
            self.assertFalse(result["checkpoint_may_be_stale"])
            self.assertEqual(provider.epoch, 1)
            self.assertEqual(provider.cursor, 0)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["training_state"]["completed_epochs"], 1)
            self.assertEqual(payload["training_state"]["global_step"], 2)
            self.assertEqual(payload["data_source_state"]["epoch"], 1)
            self.assertEqual(payload["data_source_state"]["cursor"], 0)

    def test_update_telemetry_records_partial_accumulation_and_sampled_parameter_delta(self):
        model = build_model(self.config())
        result = train_native_transformer(
            model,
            self.batches()[:1],
            config=NativeTrainingConfig(
                epochs=1, gradient_accumulation_steps=2,
                track_update_telemetry=True, seed=311,
            ),
        )
        records = result["history"][0]["update_telemetry"]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["global_step"], 1)
        self.assertEqual(record["microbatch_count"], 1)
        self.assertTrue(record["partial_accumulation_group"])
        self.assertGreater(record["effective_target_tokens"], 0)
        self.assertGreater(record["sampled_parameter_values"], 0)
        self.assertGreater(record["sampled_delta_norm"], 0.0)
        self.assertGreater(record["grad_norm_pre_clip"], 0.0)
        self.assertLessEqual(record["grad_norm_post_clip"], 1.00001)
        self.assertGreaterEqual(record["sampled_relative_update"], 0.0)

    def test_update_telemetry_trace_is_bounded_but_summary_covers_all_updates(self):
        model = build_model(self.config())
        result = train_native_transformer(
            model,
            self.batches(),
            config=NativeTrainingConfig(
                epochs=1, track_update_telemetry=True,
                update_telemetry_max_records=1, seed=312,
            ),
        )
        record = result["history"][0]
        self.assertEqual(len(record["update_telemetry"]), 1)
        summary = record["update_telemetry_summary"]
        self.assertEqual(summary["update_count"], 2)
        self.assertTrue(summary["trace_records_truncated"])
        self.assertEqual(summary["trace_record_limit"], 1)
        self.assertGreater(summary["total_effective_target_tokens"], 0)
        token_stats = summary["metrics"]["effective_target_tokens"]
        self.assertGreaterEqual(token_stats["max"], token_stats["min"])
        self.assertGreater(token_stats["mean"], 0.0)

    def test_update_telemetry_attributes_effective_tokens_to_source_dialogues(self):
        model = build_model(self.config())
        batches = self.batches()
        batches[0]["data_provenance"] = [{
            "dialogue_id": "dialogue-A", "supervised_target_tokens": 4,
            "turn_index": 0, "chunk_index": 0,
        }]
        batches[1]["data_provenance"] = [{
            "dialogue_id": "dialogue-B", "supervised_target_tokens": 4,
            "turn_index": 2, "chunk_index": 0,
        }]
        result = train_native_transformer(
            model, batches,
            config=NativeTrainingConfig(epochs=1, track_update_telemetry=True, seed=314),
        )
        record = result["history"][0]
        updates = record["update_telemetry"]
        self.assertEqual(updates[0]["dialogue_target_tokens"], {"dialogue-A": 4})
        self.assertEqual(updates[1]["dialogue_target_tokens"], {"dialogue-B": 4})
        summary = record["update_telemetry_summary"]
        self.assertEqual(summary["dialogue_count"], 2)
        self.assertEqual(
            summary["dialogue_target_tokens_top"],
            [
                {"dialogue_id": "dialogue-A", "target_tokens": 4},
                {"dialogue_id": "dialogue-B", "target_tokens": 4},
            ],
        )

    def test_update_telemetry_merges_dialogue_contributions_across_microbatches(self):
        model = build_model(self.config())
        batches = self.batches()
        for batch in batches:
            batch["data_provenance"] = [{
                "dialogue_id": "dialogue-A", "supervised_target_tokens": 4,
            }]
        result = train_native_transformer(
            model, batches,
            config=NativeTrainingConfig(
                epochs=1, gradient_accumulation_steps=2,
                track_update_telemetry=True, seed=316,
            ),
        )
        record = result["history"][0]
        self.assertEqual(len(record["update_telemetry"]), 1)
        update = record["update_telemetry"][0]
        self.assertEqual(update["microbatch_count"], 2)
        self.assertFalse(update["partial_accumulation_group"])
        self.assertEqual(update["effective_target_tokens"], 8)
        self.assertEqual(update["dialogue_count"], 1)
        self.assertEqual(update["dialogue_target_tokens"], {"dialogue-A": 8})
        summary = record["update_telemetry_summary"]
        self.assertEqual(summary["dialogue_count"], 1)
        self.assertEqual(
            summary["dialogue_target_tokens_top"],
            [{"dialogue_id": "dialogue-A", "target_tokens": 8}],
        )

    def test_update_telemetry_rejects_source_token_count_mismatch(self):
        model = build_model(self.config())
        batch = self.batches()[0]
        batch["data_provenance"] = [{
            "dialogue_id": "dialogue-A", "supervised_target_tokens": 3,
        }]
        with self.assertRaisesRegex(ValueError, "does not match model loss_token_count"):
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(epochs=1, track_update_telemetry=True, seed=315),
            )
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_provenance_mismatch_clears_prior_microbatch_gradients(self):
        model = build_model(self.config())
        batches = self.batches()
        batches[0]["data_provenance"] = [{
            "dialogue_id": "dialogue-A", "supervised_target_tokens": 4,
        }]
        batches[1]["data_provenance"] = [{
            "dialogue_id": "dialogue-B", "supervised_target_tokens": 3,
        }]
        with self.assertRaisesRegex(ValueError, "does not match model loss_token_count"):
            train_native_transformer(
                model, batches,
                config=NativeTrainingConfig(
                    epochs=1, gradient_accumulation_steps=2,
                    track_update_telemetry=True, seed=317,
                ),
            )
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_update_telemetry_is_opt_in(self):
        model = build_model(self.config())
        result = train_native_transformer(
            model, self.batches()[:1],
            config=NativeTrainingConfig(epochs=1, seed=313),
        )
        self.assertNotIn("update_telemetry", result["history"][0])

    def test_partial_epoch_stop_skips_checkpoint_callback_and_marks_store_stale(self):
        model = build_model(self.config())
        committed = []
        result = train_native_transformer(
            model,
            self.batches(),
            config=NativeTrainingConfig(epochs=1, max_steps=1, seed=97),
            checkpoint_callback=lambda **payload: committed.append(payload),
        )
        self.assertTrue(result["stopped_at_max_steps"])
        self.assertTrue(result["checkpoint_may_be_stale"])
        self.assertEqual(committed, [])


if __name__ == "__main__":
    unittest.main()
