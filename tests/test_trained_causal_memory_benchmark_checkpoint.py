import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.long_context_causal import (
    LongContextCausalTrainer,
    save_long_context_causal_checkpoint,
)
from adgi.native_transformer import ADGINativeTransformer, NativeTransformerConfig
from scripts.benchmark_long_context_runtime import _load_trained_causal_memory_checkpoint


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
    def test_restores_model_and_causal_memory_with_exact_identity(self):
        tokenizer_metadata = {"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}
        source_model = _model()
        source_trainer = _trainer(source_model)
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=3,
                tokenizer_fingerprint=hashlib.sha256(json.dumps({"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
                data_manifest_sha256="a" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            restored, global_step, digest, restored_identity = _load_trained_causal_memory_checkpoint(
                str(checkpoint),
                target_model,
                tokenizer_metadata,
                chunk_tokens=8,
                memory_capacity=4,
                memory_slots=2,
            )
        self.assertEqual(global_step, 3)
        self.assertEqual(len(digest), 64)
        self.assertEqual(restored_identity["tokenizer_fingerprint"], hashlib.sha256(json.dumps({"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest())
        self.assertIsNotNone(restored.causal_memory_runtime)
        source_state = source_trainer.state_dict()
        restored_state = restored.state_dict()
        self.assertEqual(source_state.keys(), restored_state.keys())
        for name, value in source_state.items():
            self.assertTrue(torch.equal(value, restored_state[name]), name)

    def test_restores_non_default_memory_auxiliary_coefficient_from_checkpoint_identity(self):
        tokenizer_metadata = {"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}
        source_trainer = _trainer(_model(), memory_aux_loss_coefficient=0.1)
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        fingerprint = hashlib.sha256(json.dumps(tokenizer_metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal-coefficient.pt"
            save_long_context_causal_checkpoint(
                checkpoint, source_trainer, optimizer=optimizer, global_step=2,
                tokenizer_fingerprint=fingerprint, data_manifest_sha256="d" * 64,
                optimizer_config={"lr": 1e-4}, tokenizer_metadata=tokenizer_metadata,
            )
            restored, global_step, _, identity = _load_trained_causal_memory_checkpoint(
                str(checkpoint), _model(), tokenizer_metadata,
                chunk_tokens=8, memory_capacity=4, memory_slots=2,
            )
        self.assertEqual(global_step, 2)
        self.assertEqual(identity["memory_aux_loss_coefficient"], 0.1)
        self.assertEqual(restored.memory_aux_loss_coefficient, 0.1)
    def test_rejects_malformed_trainer_state_without_partial_model_restore(self):
        tokenizer_metadata = {"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal.pt"
            save_long_context_causal_checkpoint(
                checkpoint, source_trainer, optimizer=optimizer, global_step=1,
                tokenizer_fingerprint=hashlib.sha256(json.dumps({"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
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

    def test_rejects_tokenizer_or_memory_dimension_mismatch_before_restore(self):
        tokenizer_metadata = {"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}
        source_trainer = _trainer(_model())
        optimizer = torch.optim.AdamW(source_trainer.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "long-context-causal.pt"
            save_long_context_causal_checkpoint(
                checkpoint,
                source_trainer,
                optimizer=optimizer,
                global_step=1,
                tokenizer_fingerprint=hashlib.sha256(json.dumps({"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 1, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
                data_manifest_sha256="b" * 64,
                optimizer_config={"lr": 1e-4},
                tokenizer_metadata=tokenizer_metadata,
            )
            target_model = _model()
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "metadata is invalid"):
                _load_trained_causal_memory_checkpoint(
                    str(checkpoint),
                    target_model,
                    {"tokenizer": "adgi-utf8-byte-tokenizer-v1", "vocab_size": 260, "special_tokens": {"pad": 0, "bos": 9, "eos": 2, "unk": 3}, "encoding": "utf-8 bytes mapped to token_id=byte+4"},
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
