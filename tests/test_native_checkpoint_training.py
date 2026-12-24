import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.checkpoint_store import CheckpointStore
from adgi.native_checkpoint_store import (
    NativeCheckpointStoreWriter,
    resume_native_training_from_store,
)
from adgi.native_data import build_stateful_text_dataloaders
from adgi.native_training import NativeTrainingConfig, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeCheckpointStoreTrainerTests(unittest.TestCase):
    def test_writer_recovers_lost_commit_response_after_lease_release(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(Path(directory) / "checkpoint-store")
            model_config = NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            )
            model = build_model(model_config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            writer = NativeCheckpointStoreWriter(
                store, "retry-session", "retry-writer", lease_seconds=300,
            )
            checkpoint = {
                "model": model,
                "optimizer": optimizer,
                "training_state": {"completed_epochs": 1, "global_step": 2},
                "tokenizer_metadata": {"fingerprint": "retry-test"},
            }
            original_commit = store.commit_checkpoint
            calls = {"count": 0}

            def commit_then_lose_response(*args, **kwargs):
                committed = original_commit(*args, **kwargs)
                calls["count"] += 1
                if calls["count"] == 1:
                    raise RuntimeError("injected lost commit response")
                return committed

            from unittest.mock import patch
            try:
                with patch.object(
                    store, "commit_checkpoint", side_effect=commit_then_lose_response,
                ):
                    with self.assertRaisesRegex(RuntimeError, "lost commit response"):
                        writer(**checkpoint)
                self.assertEqual(store.get_head("retry-session")["generation"], 1)
                store.release_lease(
                    "retry-session", "retry-writer", writer.fencing_token,
                )
                replayed = writer(**checkpoint)
                self.assertEqual(replayed["generation"], 1)
                self.assertTrue(replayed["replayed"])
                self.assertEqual(store.get_head("retry-session")["generation"], 1)
                self.assertEqual(calls["count"], 1)
            finally:
                writer.close()

    def test_epoch_commit_and_store_resume_run_on_isolated_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {
                    "id": f"document-{index}",
                    "text": ("ADGI object store checkpoint resume preserves training state. " * 8)
                    + f"record {index}",
                }
                for index in range(10)
            ]
            import json
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            store = CheckpointStore(root / "checkpoint-store")
            source, validation, manifest = build_stateful_text_dataloaders(
                corpus, batch_size=2, max_seq_len=16, seed=53,
            )
            config = NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            )
            first_model = build_model(config)
            first_optimizer = torch.optim.AdamW(first_model.parameters(), lr=1e-3)
            writer = NativeCheckpointStoreWriter(
                store, "pretrain-session", "writer-initial", lease_seconds=300,
            )
            try:
                first = train_native_transformer(
                    first_model,
                    None,
                    train_batch_factory=lambda provider: provider.iter_batches(),
                    data_stateful=source,
                    require_data_source_state=True,
                    require_data_source_preflight=True,
                    config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=53),
                    validation_batches=validation,
                    optimizer=first_optimizer,
                    tokenizer_metadata={"corpus": manifest},
                    checkpoint_callback=writer,
                )
            finally:
                writer.close()

            self.assertEqual(first["completed_epochs"], 1)
            head_one = store.get_head("pretrain-session")
            self.assertEqual(head_one["generation"], 1)
            self.assertEqual(source.state_dict()["epoch"], 1)

            resume_source, resume_validation, resume_manifest = build_stateful_text_dataloaders(
                corpus, batch_size=2, max_seq_len=16, seed=53,
            )
            self.assertEqual(resume_manifest, manifest)
            caller_model = build_model(config)
            caller_optimizer = torch.optim.AdamW(caller_model.parameters(), lr=1e-3)
            caller_before = {
                name: value.detach().clone()
                for name, value in caller_model.state_dict().items()
            }

            resumed = resume_native_training_from_store(
                store,
                "pretrain-session",
                caller_model,
                owner="writer-resume",
                data_stateful=resume_source,
                train_batch_factory=lambda provider: provider.iter_batches(),
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=53),
                tokenizer_metadata={"corpus": manifest},
                optimizer=caller_optimizer,
                validation_batches=resume_validation,
                device="cpu",
                lease_seconds=300,
            )

            self.assertEqual(resumed["completed_epochs"], 2)
            self.assertTrue(resumed["data_source_state_restored"])
            self.assertTrue(resumed["data_source_preflight_performed"])
            self.assertEqual(resumed["data_stateful"].state_dict()["epoch"], 2)
            self.assertEqual(resumed["checkpoint_store_head"]["generation"], 2)
            self.assertEqual(store.get_head("pretrain-session")["generation"], 2)
            self.assertIsNot(resumed["model"], caller_model)
            for name, value in caller_model.state_dict().items():
                self.assertTrue(torch.equal(value, caller_before[name]))


if __name__ == "__main__":
    unittest.main()
