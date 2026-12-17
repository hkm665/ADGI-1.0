from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_tokenizer_corpus import audit, load_rows


def row(record_id: str, text: str, split: str = "train", family: str | None = None) -> dict:
    return {
        "id": record_id,
        "text": text,
        "source_url": f"https://example.org/{record_id}",
        "license": "CC-BY-4.0",
        "license_status": "approved",
        "permitted_uses": ["tokenizer_training", "evaluation"],
        "source_family": family or record_id,
        "split": split,
        "language": "en",
        "domain": "test",
    }


class TokenizerCorpusDedupAuditTests(unittest.TestCase):
    def test_exact_duplicates_are_deduplicated_within_split(self) -> None:
        rows = [row("a", "same text"), row("b", "same text"), row("c", "different")]
        report = audit(rows)
        self.assertEqual(report["deduplicated_by_split"]["train"]["records"], 2)
        self.assertEqual(report["removed_record_ids"], ["b"])
        self.assertEqual(report["status"], "audited")

    def test_cross_split_exact_duplicate_is_blocked(self) -> None:
        rows = [row("a", "identical source text", "train"),
                row("b", "identical source text", "test")]
        report = audit(rows)
        self.assertEqual(len(report["cross_split_leakage_clusters"]), 1)
        self.assertEqual(report["status"], "blocked_cross_split_leakage")

    def test_near_duplicate_candidate_explosion_fails_closed(self) -> None:
        rows = [row("a", "alpha beta gamma"),
                row("b", "alpha  beta gamma"),
                row("c", "alpha   beta gamma")]
        with self.assertRaisesRegex(ValueError, "candidate limit exceeded"):
            audit(rows, max_candidate_pairs=1)

    def test_exact_duplicate_copies_do_not_consume_candidate_budget(self) -> None:
        rows = [row("a", "same exact text"), row("b", "same exact text")]
        report = audit(rows, max_candidate_pairs=1)
        self.assertEqual(report["algorithm"]["candidate_pairs_checked"], 0)
        self.assertEqual(report["removed_record_ids"], ["b"])

    def test_source_family_must_not_cross_splits(self) -> None:
        rows = [row("a", "first document", "train", "repo/doc-family"),
                row("b", "unrelated wording", "validation", "repo/doc-family")]
        report = audit(rows)
        self.assertIn("repo/doc-family", report["source_family_leakage"])
        self.assertEqual(report["status"], "blocked_cross_split_leakage")

    def test_metadata_is_mandatory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            item = row("a", "valid")
            del item["license"]
            path.write_text(json.dumps(item) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "license"):
                load_rows(path)

    def test_unapproved_license_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            item = row("a", "valid")
            item["license_status"] = "review_required"
            path.write_text(json.dumps(item) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "license_status"):
                load_rows(path)

    def test_tokenizer_training_permission_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            item = row("a", "valid")
            item["permitted_uses"] = ["evaluation"]
            path.write_text(json.dumps(item) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tokenizer_training"):
                load_rows(path)

    def test_unicode_normalization_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            records = [row("a", "e\u0301"), row("b", "\u00e9")]
            path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records),
                            encoding="utf-8")
            loaded = load_rows(path)
            report = audit(loaded)
            self.assertEqual(report["removed_record_ids"], ["b"])
            self.assertEqual(report["input"]["utf8_bytes"], 4)


if __name__ == "__main__":
    unittest.main()
