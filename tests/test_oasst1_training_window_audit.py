import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from scripts.audit_oasst1_training_windows import audit


class OASST1WindowAuditTests(unittest.TestCase):
    def test_counts_role_markers_and_document_eos_in_exact_overlapping_windows(self):
        tokenizer = ByteBPETokenizer.train(
            ["User:\\nquestion\\n\\nAssistant:\\nanswer " * 8], vocab_size=280
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents = root / "documents.jsonl"
            checkpoint = root / "checkpoint.pt"
            documents.write_text(
                json.dumps({"id": "tree-1", "text": "User:\\nquestion\\n\\nAssistant:\\nanswer " * 8}) + "\\n",
                encoding="utf-8",
            )
            torch.save({"tokenizer_metadata": tokenizer.to_metadata()}, checkpoint)
            report = audit(documents, checkpoint, max_seq_len=32)

        counts = report["counts"]
        self.assertGreater(counts["windows"], 1)
        self.assertGreater(counts["windows_with_user_marker"], 0)
        self.assertGreater(counts["windows_with_assistant_marker"], 0)
        self.assertGreater(counts["eos_targets"], 0)
        self.assertEqual(counts["eos_targets"], 1)
        self.assertEqual(counts["windows_with_eos_target"], 1)
        self.assertIn("interpretation_limit", report)


if __name__ == "__main__":
    unittest.main()
