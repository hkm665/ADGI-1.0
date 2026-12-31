import hashlib
import tempfile
import unittest
from pathlib import Path

from adgi.native_transformer import ByteTokenizer
from scripts.evaluate_native_pretrain_generation import _checkpoint_identity_manifest


class NativeGenerationEvaluationIdentityTests(unittest.TestCase):
    def test_byte_tokenizer_manifest_is_stable_and_binds_checkpoint_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint-fixture")
            restored = {
                "tokenizer_metadata": {"kind": "byte-utf8-v1"},
                "training_state": {"model_version": "fixture-model-v1"},
            }
            first = _checkpoint_identity_manifest(checkpoint, restored, ByteTokenizer())
            second = _checkpoint_identity_manifest(checkpoint, restored, ByteTokenizer())

            self.assertEqual(first, second)
            self.assertEqual(first["schema"], "adgi-native-inference-manifest-v1")
            self.assertEqual(
                first["checkpoint_sha256"],
                hashlib.sha256(b"checkpoint-fixture").hexdigest(),
            )
            self.assertEqual(first["model_version"], "fixture-model-v1")
            self.assertEqual(first["tokenizer"], "utf8-byte-v1")
            self.assertEqual(first["vocab_size"], ByteTokenizer().vocab_size)
            self.assertEqual(len(first["tokenizer_fingerprint"]), 64)
            self.assertEqual(first["prompt_contract_version"], "adgi-semantic-frame-v1")

    def test_missing_model_version_falls_back_to_checkpoint_digest_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint-without-version")
            manifest = _checkpoint_identity_manifest(
                checkpoint,
                {"tokenizer_metadata": {"kind": "byte-utf8-v1"}},
                ByteTokenizer(),
            )
            self.assertEqual(
                manifest["model_version"], manifest["checkpoint_sha256"][:16]
            )

    def test_manifest_preserves_explicit_prompt_contract_version(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint-with-prompt-version")
            manifest = _checkpoint_identity_manifest(
                checkpoint,
                {"tokenizer_metadata": {
                    "kind": "byte-utf8-v1",
                    "prompt_contract_version": "adgi-semantic-frame-v2",
                }},
                ByteTokenizer(),
            )
            self.assertEqual(
                manifest["prompt_contract_version"], "adgi-semantic-frame-v2"
            )

    def test_manifest_changes_when_checkpoint_bytes_change(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint-a")
            restored = {"tokenizer_metadata": {"kind": "byte-utf8-v1"}}
            first = _checkpoint_identity_manifest(checkpoint, restored, ByteTokenizer())
            checkpoint.write_bytes(b"checkpoint-b")
            second = _checkpoint_identity_manifest(checkpoint, restored, ByteTokenizer())
            self.assertNotEqual(first["checkpoint_sha256"], second["checkpoint_sha256"])


if __name__ == "__main__":
    unittest.main()
