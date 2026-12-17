import tempfile
import unittest
from pathlib import Path

from adgi.native_transformer import ByteTokenizer
from adgi.native_tokenizer_artifact import save_tokenizer_artifact
from scripts.run_single_document_fit_transfer import (
    _read_document, _tokenize, EXPECTED_BYTES, build_parser, run_experiment,
)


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

    def test_smoke_profile_runs_training_and_heldout_evaluation_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = (b"the system processes evidence and verifies each source. " * 4)[:128]
            heldout = (b"another document tests transfer without training leakage. " * 4)[:128]
            train_path = root / "train.txt"
            heldout_path = root / "heldout.txt"
            tokenizer_path = root / "tokenizer.json"
            output_path = root / "report.json"
            train_path.write_bytes(train)
            heldout_path.write_bytes(heldout)
            save_tokenizer_artifact(ByteTokenizer(), tokenizer_path)

            args = build_parser().parse_args([
                "--train-document", str(train_path),
                "--heldout-document", str(heldout_path),
                "--tokenizer-artifact", str(tokenizer_path),
                "--output", str(output_path),
                "--profile", "smoke",
                "--expected-bytes", "128",
                "--chunk-size", "32",
                "--memory-slots", "4",
                "--chunk-latents", "2",
                "--gradient-horizon-chunks", "2",
                "--epochs", "1",
                "--device", "cpu",
                "--cpu-threads", "1",
            ])
            report = run_experiment(args)
            self.assertEqual(report["status"], "MEASURED")
            self.assertNotEqual(
                report["train_document"]["sha256"],
                report["heldout_document"]["sha256"],
            )
            self.assertEqual(len(report["history"]), 1)
            epoch = report["history"][0]
            self.assertTrue(epoch["train"]["target_coverage_exactly_once"])
            self.assertTrue(epoch["heldout"]["target_coverage_exactly_once"])
            self.assertGreater(epoch["training_backward_windows"], 1)
            self.assertGreater(epoch["train"]["memory_updates"], 0)
            self.assertTrue(output_path.is_file())
            serialized = output_path.read_text(encoding="utf-8")
            self.assertNotIn(train.decode("utf-8"), serialized)
            self.assertNotIn(heldout.decode("utf-8"), serialized)

    def test_byte_tokenizer_round_trip_ids_include_boundaries(self):
        tokenizer = ByteTokenizer()
        ids = _tokenize(tokenizer, "订单".encode("utf-8"))
        self.assertEqual(ids[0], tokenizer.BOS)
        self.assertEqual(ids[-1], tokenizer.EOS)
        self.assertEqual(tokenizer.decode(ids), "订单")


if __name__ == "__main__":
    unittest.main()
