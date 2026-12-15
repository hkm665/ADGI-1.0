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



    def test_lora_injection_invalid_rank_does_not_freeze_base(self):
        from adgi.native_parameter_efficient import inject_lora_adapters
        model = build_model(self.config())
        with self.assertRaisesRegex(ValueError, "exceeds target dimensions"):
            inject_lora_adapters(
                model, rank=10_000, target_suffixes=("attention.q_proj",)
            )
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_lora_artifact_config_must_match_actual_host_model(self):
        import hashlib
        from adgi.native_parameter_efficient import (
            inject_lora_adapters, load_lora_adapter, save_lora_adapter,
        )
        model = build_model(self.config())
        inject_lora_adapters(model, rank=2, target_suffixes=("attention.q_proj",))
        config = self.config().to_dict()
        wrong_config = dict(config)
        wrong_config["vocab_size"] += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            with self.assertRaisesRegex(ValueError, "host model configuration"):
                save_lora_adapter(
                    path, model, base_checkpoint_sha256=hashlib.sha256(b"base").hexdigest(),
                    model_config=wrong_config, tokenizer_metadata={},
                )
            save_lora_adapter(
                path, model, base_checkpoint_sha256=hashlib.sha256(b"base").hexdigest(),
                model_config=config, tokenizer_metadata={},
            )
            other = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=64, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=128, max_seq_len=16, dropout=0.0,
            ))
            inject_lora_adapters(other, rank=2, target_suffixes=("attention.q_proj",))
            with self.assertRaisesRegex(ValueError, "host model configuration"):
                load_lora_adapter(
                    path, other, expected_base_checkpoint_sha256=hashlib.sha256(b"base").hexdigest(),
                    expected_model_config=config, expected_tokenizer_metadata={},
                )

    def test_lora_loading_is_atomic_when_later_entry_is_invalid(self):
        import hashlib
        from adgi.native_parameter_efficient import (
            inject_lora_adapters, load_lora_adapter, save_lora_adapter,
        )
        model = build_model(self.config())
        inject_lora_adapters(
            model, rank=2, alpha=4.0,
            target_suffixes=("attention.q_proj", "attention.v_proj"),
        )
        base_sha = hashlib.sha256(b"base").hexdigest()
        config = self.config().to_dict()
        tokenizer = {"tokenizer": "utf8-byte-v1"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            save_lora_adapter(
                path, model, base_checkpoint_sha256=base_sha,
                model_config=config, tokenizer_metadata=tokenizer,
            )
            payload = torch.load(path, weights_only=True)
            names = sorted(payload["adapters"])
            first, second = names
            payload["adapters"][first]["A"].fill_(0.25)
            payload["adapters"][second]["B"].fill_(float("nan"))
            torch.save(payload, path)
            restored = build_model(self.config())
            inject_lora_adapters(
                restored, rank=2, alpha=4.0,
                target_suffixes=("attention.q_proj", "attention.v_proj"),
            )
            first_module = dict(restored.named_modules())[first]
            before = first_module.lora_A.detach().clone()
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_lora_adapter(
                    path, restored, expected_base_checkpoint_sha256=base_sha,
                    expected_model_config=config, expected_tokenizer_metadata=tokenizer,
                )
            self.assertTrue(torch.equal(before, first_module.lora_A))

    def test_lora_adapters_train_separately_and_bind_to_base_checkpoint(self):
        import hashlib
        from adgi.native_parameter_efficient import (
            inject_lora_adapters, load_lora_adapter, save_lora_adapter,
        )
        model = build_model(self.config())
        reference = build_model(self.config())
        reference.load_state_dict(model.state_dict())
        batch = self.batches()[0]
        reference.eval()
        with torch.no_grad():
            reference_logits = reference(**batch)["logits"]
        summary = inject_lora_adapters(
            model, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",),
        )
        model.eval()
        with torch.no_grad():
            initial_lora_logits = model(**batch)["logits"]
        self.assertTrue(torch.allclose(reference_logits, initial_lora_logits, atol=1e-7, rtol=1e-6))
        model.train()
        self.assertGreater(summary["trainable_parameters"], 0)
        self.assertLess(summary["trainable_parameters"], summary["total_parameters"])
        base_parameters = {
            name: p.detach().clone() for name, p in model.named_parameters()
            if not p.requires_grad
        }
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-2,
        )
        trainable_before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        optimizer.zero_grad(set_to_none=True)
        model(**{**batch, "labels": batch["input_ids"]})["loss"].backward()
        optimizer.step()
        self.assertTrue(any(
            not torch.equal(trainable_before[name], parameter)
            for name, parameter in model.named_parameters()
            if name in trainable_before
        ))
        self.assertTrue(all(torch.equal(base_parameters[n], p) for n, p in model.named_parameters() if n in base_parameters))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            base_sha = hashlib.sha256(b"base-checkpoint-fixture").hexdigest()
            config = self.config().to_dict()
            tokenizer = {"tokenizer": "utf8-byte-v1"}
            save_lora_adapter(
                path, model, base_checkpoint_sha256=base_sha,
                model_config=config, tokenizer_metadata=tokenizer,
            )
            restored = build_model(self.config())
            inject_lora_adapters(restored, rank=2, alpha=4.0, target_suffixes=("attention.q_proj",))
            load_lora_adapter(
                path, restored, expected_base_checkpoint_sha256=base_sha,
                expected_model_config=config, expected_tokenizer_metadata=tokenizer,
            )
            for (name_a, module_a), (name_b, module_b) in zip(
                [(n,m) for n,m in model.named_modules() if hasattr(m,"lora_A")],
                [(n,m) for n,m in restored.named_modules() if hasattr(m,"lora_A")],
            ):
                self.assertEqual(name_a, name_b)
                self.assertTrue(torch.equal(module_a.lora_A, module_b.lora_A))
                self.assertTrue(torch.equal(module_a.lora_B, module_b.lora_B))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_lora_adapter(
                    path, restored, expected_base_checkpoint_sha256="0"*64,
                    expected_model_config=config, expected_tokenizer_metadata=tokenizer,
                )
            mismatched_dropout = build_model(self.config())
            inject_lora_adapters(
                mismatched_dropout, rank=2, alpha=4.0, dropout=0.1,
                target_suffixes=("attention.q_proj",),
            )
            with self.assertRaisesRegex(ValueError, "dropout mismatch"):
                load_lora_adapter(
                    path, mismatched_dropout,
                    expected_base_checkpoint_sha256=base_sha,
                    expected_model_config=config, expected_tokenizer_metadata=tokenizer,
                )

if __name__ == "__main__":
    unittest.main()
