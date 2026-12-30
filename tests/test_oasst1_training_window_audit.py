import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from scripts.audit_oasst1_training_windows import (
    _assistant_target_context_coverage, _encode_document_fast, _encode_fast, audit,
)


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


    def test_matching_user_marker_visibility_is_measured_per_answer_target(self):
        short_text = "User:\nquestion\n\nAssistant:\n" + ("answer " * 8)
        tokenizer = ByteBPETokenizer.train([short_text], vocab_size=300)
        short_ids = _encode_document_fast(
            tokenizer, short_text, [len(short_text)]
        )
        short_counts, _, short_turns = _assistant_target_context_coverage(
            short_text, tokenizer, short_ids, max_seq_len=128,
            assistant_turn_end_offsets=[len(short_text)],
        )
        self.assertGreater(short_counts["assistant_targets_with_matching_user_marker_visible"], 0)
        self.assertEqual(
            short_counts["assistant_targets_without_matching_user_marker_visible"], 0
        )
        self.assertEqual(
            short_counts["assistant_targets_with_full_matching_user_content_visible"],
            short_counts["assistant_answer_target_tokens"],
        )
        self.assertEqual(len(short_turns), 1)
        self.assertEqual(short_turns[0]["targets_with_full_question_content_visible"], short_turns[0]["answer_target_tokens"])

    def test_long_user_question_falls_out_of_causal_window_for_answer_targets(self):
        text_value = "User:\n" + ("question " * 90) + "\n\nAssistant:\n" + ("answer " * 30)
        # Keep byte-level tokens so the long prompt cannot be compressed into
        # a few repeated BPE merges learned from this very fixture.
        tokenizer = ByteBPETokenizer.train(["unrelated seed text"], vocab_size=260)
        ids = _encode_document_fast(tokenizer, text_value, [len(text_value)])
        counts, _, long_turns = _assistant_target_context_coverage(
            text_value, tokenizer, ids, max_seq_len=32,
            assistant_turn_end_offsets=[len(text_value)],
        )
        self.assertGreater(counts["assistant_answer_target_tokens"], 0)
        self.assertGreater(counts["assistant_targets_without_matching_user_marker_visible"], 0)
        self.assertGreater(counts["assistant_targets_question_truncated_by_window"], 0)
        self.assertEqual(counts["assistant_targets_with_matching_user_marker_visible"], 0)
        self.assertGreater(counts["assistant_targets_with_any_matching_user_content_visible"], 0)
        self.assertLess(
            counts["assistant_targets_with_any_matching_user_content_visible"],
            counts["assistant_answer_target_tokens"],
        )
        self.assertEqual(counts["assistant_targets_with_full_matching_user_content_visible"], 0)
        self.assertEqual(len(long_turns), 1)
        self.assertGreater(long_turns[0]["targets_with_any_question_content_visible"], 0)
        self.assertLess(
            long_turns[0]["targets_with_any_question_content_visible"],
            long_turns[0]["answer_target_tokens"],
        )

    def test_authoritative_turn_offsets_ignore_role_like_text_inside_answer(self):
        first_end = len("User:\nfirst question\n\nAssistant:\nanswer text")
        text_value = (
            "User:\nfirst question\n\nAssistant:\nanswer text\n"
            "Assistant:\nthis is quoted content, not a new turn\n"
            "User:\nsecond question\n\nAssistant:\nsecond answer"
        )
        offsets = [first_end, len(text_value)]
        tokenizer = ByteBPETokenizer.train(["unrelated seed text"], vocab_size=260)
        ids = _encode_document_fast(tokenizer, text_value, offsets)
        counts, _, turns = _assistant_target_context_coverage(
            text_value, tokenizer, ids, max_seq_len=128,
            assistant_turn_end_offsets=offsets,
        )
        self.assertEqual(len(turns), 2)
        self.assertEqual(counts["assistant_answer_target_tokens"],
                         sum(turn["answer_target_tokens"] for turn in turns))

    def test_question_visibility_never_decreases_with_larger_context(self):
        text_value = (
            "User:\\n" + ("question details " * 20)
            + "\\n\\nAssistant:\\n" + ("answer continuation " * 40)
        )
        tokenizer = ByteBPETokenizer.train(["unrelated seed text"], vocab_size=260)
        ids = _encode_document_fast(tokenizer, text_value, [len(text_value)])
        fractions = []
        for context_length in (32, 64, 128, 256):
            counts, _, _ = _assistant_target_context_coverage(
                text_value, tokenizer, ids, max_seq_len=context_length,
                assistant_turn_end_offsets=[len(text_value)],
            )
            fractions.append(
                counts["matching_user_content_visibility_fraction_sum"]
                / counts["assistant_answer_target_tokens"]
            )
        self.assertEqual(fractions, sorted(fractions))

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
            report = audit(documents, checkpoint, max_seq_len=32, split_training_data=False)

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
            report = audit(documents, checkpoint, max_seq_len=32, split_training_data=False)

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

