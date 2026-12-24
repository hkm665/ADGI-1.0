import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.checkpoint_store import CheckpointStore
from adgi.native_checkpoint_import import import_native_checkpoint_file_to_store
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeCheckpointImportTests(unittest.TestCase):
    def test_import_preserves_original_bytes_and_reports_legacy_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = build_model(NativeTransformerConfig(
                vocab_size=32, d_model=16, n_layers=1, n_heads=2,
                n_kv_heads=1, d_ff=32, max_seq_len=16, dropout=0.0,
            ))
            source = root / "legacy.pt"
            save_native_checkpoint(
                source, model,
                training_state={"completed_epochs": 2, "global_step": 9},
                tokenizer_metadata={"tokenizer_fingerprint": "legacy-tokenizer"},
            )
            original = source.read_bytes()
            store = CheckpointStore(root / "store")
            result = import_native_checkpoint_file_to_store(
                store, "legacy-import", "migration-worker", source,
            )
            head = store.get_head("legacy-import")
            self.assertEqual(head["payload"], original)
            self.assertTrue(result["byte_preserving"])
            self.assertEqual(result["resume_field_status"], "incomplete_fields")
            self.assertIn("sampler_state", result["missing_resume_fields"])
            self.assertIn("data_source_state", result["missing_resume_fields"])
            self.assertEqual(head["generation"], 1)

    def test_invalid_checkpoint_is_rejected_without_creating_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "invalid.pt"
            torch.save({"schema": "not-adgi"}, source)
            store = CheckpointStore(root / "store")
            with self.assertRaisesRegex(ValueError, "unsupported or invalid"):
                import_native_checkpoint_file_to_store(
                    store, "must-not-exist", "migration-worker", source,
                )
            self.assertIsNone(store.get_head("must-not-exist"))


if __name__ == "__main__":
    unittest.main()
