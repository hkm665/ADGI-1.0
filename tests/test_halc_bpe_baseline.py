from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_halc_bpe_baseline import (
    _load_corpus, _matched_vocab_comparisons, _train_character_fallback,
)


class MatchedVocabularyComparisonTests(unittest.TestCase):
    def test_only_exact_actual_vocabulary_sizes_are_compared(self) -> None:
        rows = [
            {"backend": "HALC n-gram dictionary + byte fallback",
             "actual_vocab_size": 2351, "requested_vocab_size": 2351,
             "token_count": 7000, "exact_round_trip": True},
            {"backend": "Hugging Face tokenizers ByteLevel BPE (Rust)",
             "actual_vocab_size": 2351, "requested_vocab_size": 2351,
             "token_count": 6000, "target_vocab_reached": True,
             "exact_round_trip": True},
            {"backend": "HALC n-gram dictionary + byte fallback",
             "actual_vocab_size": 2351, "requested_vocab_size": 30500,
             "token_count": 7100, "exact_round_trip": True},
            {"backend": "Hugging Face tokenizers ByteLevel BPE (Rust)",
             "actual_vocab_size": 2351, "requested_vocab_size": 30500,
             "token_count": 5900, "target_vocab_reached": False,
             "exact_round_trip": True},
            {"backend": "Hugging Face tokenizers ByteLevel BPE (Rust)",
             "actual_vocab_size": 2048, "requested_vocab_size": 2048,
             "token_count": 6100, "exact_round_trip": True},
        ]
        pairs = _matched_vocab_comparisons(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["actual_vocab_size"], 2351)
        self.assertEqual(pairs[0]["halc_requested_vocab_size"], 2351)
        self.assertEqual(pairs[0]["halc_holdout_tokens"], 7000)
        self.assertAlmostEqual(pairs[0]["halc_token_delta_percent_vs_hf_bpe"], 1000 / 60)
        self.assertTrue(pairs[0]["both_exact_round_trip"])
        self.assertEqual(pairs[0]["hf_bpe_requested_vocab_size"], 2351)
        self.assertTrue(pairs[0]["hf_bpe_target_reached"])


class CharacterFallbackBaselineTests(unittest.TestCase):
    def test_provenance_jsonl_requires_clean_split_and_returns_heldout_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": "tr1", "text": "training example", "source_url": "https://example.org/tr1",
                 "license": "CC-BY-4.0", "license_status": "approved",
                 "permitted_uses": ["tokenizer_training"], "source_family": "train-family",
                 "split": "train"},
                {"id": "te1", "text": "held out example", "source_url": "https://example.org/te1",
                 "license": "CC-BY-4.0", "license_status": "approved",
                 "permitted_uses": ["tokenizer_training"], "source_family": "test-family",
                 "split": "test"},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            train, test, digest, audit_report = _load_corpus(path)
            self.assertEqual(train, ["training example"])
            self.assertEqual(test, ["held out example"])
            self.assertEqual(len(digest), 64)
            self.assertEqual(audit_report["status"], "audited")

    def test_provenance_jsonl_rejects_duplicate_rows_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            base = {"text": "duplicate text", "source_url": "https://example.org/",
                    "license": "CC-BY-4.0", "license_status": "approved",
                    "permitted_uses": ["tokenizer_training"], "split": "train"}
            rows = [
                {**base, "id": "a", "source_url": "https://example.org/a", "source_family": "a"},
                {**base, "id": "b", "source_url": "https://example.org/b", "source_family": "b"},
                {"id": "test", "text": "test only", "source_url": "https://example.org/test",
                 "license": "CC-BY-4.0", "license_status": "approved",
                 "permitted_uses": ["tokenizer_training"], "source_family": "test", "split": "test"},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "deduplicated"):
                _load_corpus(path)

    def test_seen_characters_use_character_ids_and_unseen_unicode_round_trips(self) -> None:
        result = _train_character_fallback(
            ["中文字符", "English text"],
            ["中文🙂e\u0301"],
            repeats=1,
        )
        self.assertTrue(result["exact_round_trip"])
        self.assertGreater(result["actual_vocab_size"], 256)
        self.assertEqual(result["backend"],
                         "Unicode codepoint vocabulary + fixed UTF-8 byte fallback")


if __name__ == "__main__":
    unittest.main()
