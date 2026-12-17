import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_tokenizer_artifact import (
    load_tokenizer_artifact,
    save_tokenizer_artifact,
)
from adgi.native_transformer import ByteTokenizer


class ImmutableTokenizerArtifactTests(unittest.TestCase):
    def test_bpe_artifact_round_trip_and_digest(self):
        tokenizer = ByteBPETokenizer([(101, 102), (260, 103)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            saved = save_tokenizer_artifact(tokenizer, path)
            restored, metadata = load_tokenizer_artifact(
                path, expected_sha256=saved["tokenizer_sha256"],
            )
            self.assertEqual(restored.to_metadata(), tokenizer.to_metadata())
            self.assertEqual(metadata["tokenizer_sha256"], saved["tokenizer_sha256"])

    def test_existing_artifact_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            save_tokenizer_artifact(ByteBPETokenizer(), path)
            original = path.read_bytes()
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                save_tokenizer_artifact(ByteBPETokenizer([(101, 102)]), path)
            self.assertEqual(path.read_bytes(), original)

    def test_tampered_artifact_fails_digest_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            save_tokenizer_artifact(ByteBPETokenizer(), path)
            artifact = json.loads(path.read_text(encoding="utf-8"))
            artifact["tokenizer_metadata"]["vocab_size"] += 1
            path.write_text(json.dumps(artifact), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_tokenizer_artifact(path)

    def test_fixed_byte_tokenizer_artifact_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            save_tokenizer_artifact(ByteTokenizer(), path)
            restored, _ = load_tokenizer_artifact(path)
            self.assertIsInstance(restored, ByteTokenizer)


if __name__ == "__main__":
    unittest.main()
