import tempfile
import unittest
from pathlib import Path

from adgi.native_transformer import ByteTokenizer
from adgi.native_tokenizer_artifact import save_tokenizer_artifact
from scripts.run_single_document_fit_transfer import (
    _read_document, _tokenize, build_parser, run_experiment,
)


class SingleDocumentFitTransferInputTests(unittest.TestCase):
    def test_accepts_variable_size_valid_utf8_and_returns_sha256(self):
        raw = "普通预训练样本可以按 token 长度切块。".encode("utf-8") * 7
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.txt"
            path.write_bytes(raw)
            loaded, digest = _read_document(str(path))
        self.assertEqual(loaded, raw)
        self.assertEqual(len(digest), 64)

    def test_optional_exact_size_guard_and_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_bytes(b"short valid sample")
            with self.assertRaisesRegex(ValueError, "exactly 99"):
                _read_document(str(path), expected_bytes=99)
            path.write_bytes(b"x" * 17 + bytes([0xFF]))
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
                "--memory-aux-loss-coefficient", "0.1",
                "--gradient-horizon-chunks", "2",
                "--epochs", "1",
                "--device", "cpu",
                "--cpu-threads", "1",
            ])
            report = run_experiment(args)
            self.assertEqual(report["status"], "MEASURED")
            self.assertEqual(report["memory_aux_loss_coefficient"], 0.1)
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


    def test_rejects_negative_memory_aux_loss_coefficient_before_io(self):
        args = build_parser().parse_args([
            "--train-document", "unused-train.txt",
            "--heldout-document", "unused-heldout.txt",
            "--tokenizer-artifact", "unused-tokenizer.json",
            "--output", "unused-report.json",
            "--memory-aux-loss-coefficient", "-0.1",
        ])
        with self.assertRaisesRegex(ValueError, "memory-aux-loss-coefficient must be finite and non-negative"):
            run_experiment(args)

if __name__ == "__main__":
    unittest.main()
