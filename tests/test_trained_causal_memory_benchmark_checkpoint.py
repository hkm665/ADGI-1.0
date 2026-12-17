import tempfile
import unittest
from pathlib import Path

import torch

from adgi.long_context_causal import (
    LongContextCausalTrainer,
    save_long_context_causal_checkpoint,
)
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ADGINativeTransformer, ByteTokenizer, NativeTransformerConfig
from scripts.benchmark_long_context_runtime import (
    _load_tokenizer_from_metadata,
    _load_trained_causal_memory_checkpoint,
    _tokenizer_fingerprint_from_metadata,
)


def _model():
    return ADGINativeTransformer(NativeTransformerConfig(
        vocab_size=260,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=32,
        max_seq_len=16,
        enable_lcsi=True,
    ))


def _trainer(model, *, memory_aux_loss_coefficient=0.05):
    return LongContextCausalTrainer(
        model,
        chunk_size=8,
        memory_slots=4,
        chunk_latent_count=2,
        memory_backend="causal_retrieval",
        causal_retrieval_slots=2,
        gradient_horizon_chunks=2,
        memory_aux_loss_coefficient=memory_aux_loss_coefficient,
    )


class TrainedCausalMemoryBenchmarkCheckpointTests(unittest.TestCase):
    @staticmethod
    def _tokenizer_metadata():
        return {
            "kind": "byte-utf8-v1",
            "vocab_size": 260,
        }

    @staticmethod
    def _train_one_step(trainer, optimizer):
        input_ids = torch.randint(4, 260, (1, 17), dtype=torch.long)
        result = trainer(input_ids)
        result["loss"].backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def test_runtime_tokenizer_loader_supports_byte_and_bpe_metadata(self):
        byte_metadata = self._tokenizer_metadata()
        byte_tokenizer, byte_fingerprint = _load_tokenizer_from_metadata(byte_metadata)
        self.assertIsInstance(byte_tokenizer, ByteTokenizer)
        self.assertEqual(byte_fingerprint, _tokenizer_fingerprint_from_metadata(byte_metadata))

        bpe = ByteBPETokenizer()
        bpe_metadata = bpe.to_metadata()
        bpe_tokenizer, bpe_fingerprint = _load_tokenizer_from_metadata(bpe_metadata)
        self.assertIsInstance(bpe_tokenizer, ByteBPETokenizer)
        self.assertEqual(bpe_fingerprint, _tokenizer_fingerprint_from_metadata(bpe_metadata))

    def test_restores_model_and_causal_memory_with_exact_identity(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_model = _model()
        source_trainer = _trainer(source_model, memory_aux_loss_coefficient=0.17)
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        self._train_one_step(source_trainer, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=1,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="a" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            restored, global_step, digest, identity = _load_trained_causal_memory_checkpoint(
                str(checkpoint),
                target_model,
                tokenizer_metadata,
                chunk_tokens=8,
                memory_capacity=4,
                memory_slots=2,
            )
        self.assertEqual(global_step, 1)
        self.assertEqual(len(digest), 64)
        self.assertEqual(identity["tokenizer_fingerprint"], _tokenizer_fingerprint_from_metadata(tokenizer_metadata))
        self.assertEqual(identity["memory_aux_loss_coefficient"], 0.17)
        self.assertEqual(restored.memory_aux_loss_coefficient, 0.17)
        self.assertIsNotNone(restored.causal_memory_runtime)
        source_state = source_trainer.state_dict()
        restored_state = restored.state_dict()
        self.assertEqual(source_state.keys(), restored_state.keys())
        for name, value in source_state.items():
            self.assertTrue(torch.equal(value, restored_state[name]), name)

    def test_rejects_malformed_trainer_state_without_partial_model_restore(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        self._train_one_step(source_trainer, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal.pt"
            save_long_context_causal_checkpoint(
                checkpoint, source_trainer, optimizer=optimizer, global_step=1,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="c" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            first_key = next(iter(payload["trainer_state"]))
            payload["trainer_state"].pop(first_key)
            torch.save(payload, checkpoint)
            target_model = _model()
            target_trainer = _trainer(target_model)
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "trainer state keys do not match"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint), target_model, tokenizer_metadata,
                    chunk_tokens=8, memory_capacity=4, memory_slots=2,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_rejects_zero_step_checkpoint_as_untrained(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "zero-step.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=0,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="d" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "positive global_step"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint), target_model, tokenizer_metadata,
                    chunk_tokens=8, memory_capacity=4, memory_slots=2,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_rejects_positive_step_checkpoint_without_optimizer_updates(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "no-optimizer-updates.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=1,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="f" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "no completed optimizer update"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint), target_model, tokenizer_metadata,
                    chunk_tokens=8, memory_capacity=4, memory_slots=2,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_rejects_optimizer_step_counter_mismatch(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        self._train_one_step(source_trainer, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "step-counter-mismatch.pt"
            save_long_context_causal_checkpoint(
                checkpoint, source_trainer, optimizer=optimizer, global_step=2,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="9" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "step counters do not match"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint), target_model, tokenizer_metadata,
                    chunk_tokens=8, memory_capacity=4, memory_slots=2,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_rejects_checkpoint_tensor_shape_mismatch_before_model_restore(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        self._train_one_step(source_trainer, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "shape-mismatch.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=1,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="e" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            first_key = next(iter(payload["trainer_state"]))
            original = payload["trainer_state"][first_key]
            payload["trainer_state"][first_key] = torch.empty(
                (original.numel() + 1,), dtype=original.dtype,
            )
            torch.save(payload, checkpoint)
            target_model = _model()
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "tensor schema mismatch"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint), target_model, tokenizer_metadata,
                    chunk_tokens=8, memory_capacity=4, memory_slots=2,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_rejects_tokenizer_or_memory_dimension_mismatch_before_restore(self):
        tokenizer_metadata = self._tokenizer_metadata()
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        self._train_one_step(source_trainer, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=1,
                tokenizer_fingerprint=_tokenizer_fingerprint_from_metadata(tokenizer_metadata),
                data_manifest_sha256="b" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "tokenizer fingerprint does not match"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint),
                    target_model,
                    ByteBPETokenizer().to_metadata(),
                    chunk_tokens=8,
                    memory_capacity=4,
                    memory_slots=2,
                )
            for name, value in target_model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)
            with self.assertRaisesRegex(ValueError, "identity does not match"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint),
                    _model(),
                    tokenizer_metadata,
                    chunk_tokens=8,
                    memory_capacity=8,
                    memory_slots=2,
                )


if __name__ == "__main__":
    unittest.main()
