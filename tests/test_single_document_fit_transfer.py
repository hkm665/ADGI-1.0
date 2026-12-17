import tempfile
import unittest
from pathlib import Path

from adgi.native_transformer import ByteTokenizer
from scripts.run_single_document_fit_transfer import _read_document, _tokenize, EXPECTED_BYTES


class SingleDocumentFitTransferInputTests(unittest.TestCase):
    def test_requires_exact_600_kib_valid_utf8_and_returns_sha256(self):
        raw = ("订单交付与系统验收。".encode("utf-8") * (EXPECTED_BYTES // len("订单交付与系统验收。".encode("utf-8")) + 1))[:EXPECTED_BYTES]
        # Truncation must not split a multibyte character.
        raw = raw[:len(raw.decode("utf-8", errors="ignore").encode("utf-8"))]
        raw += b" " * (EXPECTED_BYTES - len(raw))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.txt"
            path.write_bytes(raw)
            loaded, digest = _read_document(str(path))
        self.assertEqual(len(loaded), EXPECTED_BYTES)
        self.assertEqual(len(digest), 64)

    def test_rejects_wrong_size_and_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_bytes(b"too short")
            with self.assertRaisesRegex(ValueError, "exactly 614400"):
                _read_document(str(path))
            path.write_bytes(b"x" * (EXPECTED_BYTES - 1) + b"\xff")
            with self.assertRaises(UnicodeDecodeError):
                _read_document(str(path))

    def test_smoke_fixture_can_override_expected_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "smoke.txt"
            path.write_bytes(b"small valid fixture")
            raw, digest = _read_document(str(path), expected_bytes=len(b"small valid fixture"))
        self.assertEqual(raw, b"small valid fixture")
        self.assertEqual(len(digest), 64)

    def test_byte_tokenizer_round_trip_ids_include_boundaries(self):
        tokenizer = ByteTokenizer()
        ids = _tokenize(tokenizer, "订单".encode("utf-8"))
        self.assertEqual(ids[0], tokenizer.BOS)
        self.assertEqual(ids[-1], tokenizer.EOS)
        self.assertEqual(tokenizer.decode(ids), "订单")


if __name__ == "__main__":
    unittest.main()
