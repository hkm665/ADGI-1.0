import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from scripts.audit_oasst1_training_windows import _encode_fast, audit


class OASST1WindowAuditTests(unittest.TestCase):
    def test_fast_encoder_matches_reference_encoder_for_random_and_boundary_text(self):
        training = [
            "User:\nquestion\n\nAssistant:\nanswer " * 12,
            "中文自然语言对话与 English mixed text. 😀\n",
            "abababababababab\x00\t\r\n",
        ]
        tokenizer = ByteBPETokenizer.train(training, vocab_size=320)
        samples = training + ["", "a", "aaaaaa", "User:\nAssistant:\n"] 
        rng = random.Random(2718)
        alphabet = "abcabc中文🙂 \n:!?012"
        samples.extend("".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 180))) for _ in range(100))
        for sample in samples:
            with self.subTest(sample=sample[:40]):
                self.assertEqual(
                    _encode_fast(tokenizer, sample, add_bos=True, add_eos=True),
                    tokenizer.encode(sample, add_bos=True, add_eos=True),
                )


    def test_counts_eos_for_each_declared_assistant_turn(self):
        text_value = "User:\nq1\n\nAssistant:\na1\n\nUser:\nq2\n\nAssistant:\na2"
        offsets = [
            len("User:\nq1\n\nAssistant:\na1"),
            len(text_value),
        ]
        tokenizer = ByteBPETokenizer.train([text_value], vocab_size=300)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents = root / "documents.jsonl"
            checkpoint = root / "checkpoint.pt"
            documents.write_text(
                json.dumps({
                    "id": "tree-turns", "text": text_value,
                    "assistant_turn_end_offsets": offsets,
                }) + "\n",
                encoding="utf-8",
            )
            torch.save({"tokenizer_metadata": tokenizer.to_metadata()}, checkpoint)
            report = audit(documents, checkpoint, max_seq_len=32)

        counts = report["counts"]
        self.assertEqual(counts["assistant_turn_count"], 2)
        self.assertEqual(counts["assistant_turn_eos_targets"], 2)
        self.assertEqual(counts["eos_targets"], 2)
        self.assertGreater(counts["windows_with_eos_target"], 0)

    def test_counts_role_markers_and_document_eos_in_exact_overlapping_windows(self):
        tokenizer = ByteBPETokenizer.train(
            ["User:\nquestion\n\nAssistant:\nanswer " * 8], vocab_size=280
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents = root / "documents.jsonl"
            checkpoint = root / "checkpoint.pt"
            documents.write_text(
                json.dumps({"id": "tree-1", "text": "User:\nquestion\n\nAssistant:\nanswer " * 8}) + "\n",
                encoding="utf-8",
            )
            torch.save({"tokenizer_metadata": tokenizer.to_metadata()}, checkpoint)
            report = audit(documents, checkpoint, max_seq_len=32)

        counts = report["counts"]
        self.assertGreater(counts["windows"], 1)
        self.assertGreater(counts["windows_with_user_marker"], 0)
        self.assertGreater(counts["windows_with_assistant_marker"], 0)
        self.assertGreater(counts["windows_with_user_marker_in_input_context"], 0)
        self.assertGreater(counts["windows_with_assistant_marker_in_input_context"], 0)
        self.assertGreater(counts["windows_with_both_role_markers_in_input_context"], 0)
        self.assertGreater(counts["eos_targets"], 0)
        self.assertEqual(counts["eos_targets"], 1)
        self.assertEqual(counts["windows_with_eos_target"], 1)
        self.assertIn("interpretation_limit", report)


if __name__ == "__main__":
    unittest.main()

