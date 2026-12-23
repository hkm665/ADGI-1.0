import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_pretrain import main


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativePretrainCliResumeTests(unittest.TestCase):
    def test_native_pretrain_cli_saves_and_restores_stateful_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            checkpoint = root / "native-pretrain.pt"
            rows = [
                {
                    "id": f"document-{index}",
                    "text": ("ADGI learns causal language structure and resumes training. " * 8)
                    + f"record {index}",
                }
                for index in range(10)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            common = [
                "--data", str(corpus),
                "--output", str(checkpoint),
                "--epochs", "1",
                "--batch-size", "2",
                "--max-seq-len", "16",
                "--validation-fraction", "0.2",
                "--seed", "43",
                "--learning-rate", "0.001",
                "--d-model", "32",
                "--layers", "1",
                "--heads", "4",
                "--kv-heads", "2",
                "--d-ff", "64",
                "--tokenizer-vocab-size", "280",
                "--tokenizer-sample-bytes", "50000",
                "--device", "cpu",
            ]

            first_output = io.StringIO()
            with contextlib.redirect_stdout(first_output):
                self.assertEqual(main(common), 0)
            first_report = json.loads(first_output.getvalue())
            self.assertEqual(first_report["status"], "training_completed")
            self.assertFalse(first_report["data_source_state_restored"])
            self.assertTrue(checkpoint.exists())

            resumed_output = io.StringIO()
            with contextlib.redirect_stdout(resumed_output):
                self.assertEqual(main(common + ["--resume", str(checkpoint)]), 0)
            resumed_report = json.loads(resumed_output.getvalue())
            self.assertEqual(resumed_report["status"], "training_completed")
            self.assertTrue(resumed_report["data_source_state_restored"])
            self.assertTrue(resumed_report["data_source_preflight_performed"])
            self.assertEqual(len(resumed_report["history"]), 2)


if __name__ == "__main__":
    unittest.main()
