import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_oasst1_communication_corpus import audit_archive


class OASST1CommunicationAuditTests(unittest.TestCase):
    def test_reports_tree_structure_language_and_pii_counts_without_text(self):
        tree = {
            "message_tree_id": "tree-1",
            "prompt": {
                "message_id": "user-1",
                "role": "prompter",
                "lang": "en",
                "text": "Please contact person@example.org",
                "replies": [{
                    "message_id": "assistant-1",
                    "role": "assistant",
                    "lang": "en",
                    "text": "I can help with your question.",
                    "replies": [],
                }],
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "oasst.jsonl.gz"
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(tree) + "\n")
            report = audit_archive(archive)

        self.assertEqual(report["tree_id_count"], 1)
        self.assertEqual(report["counts"]["messages"], 2)
        self.assertEqual(report["eligible_assistant_targets_by_language"], {"en": 1})
        self.assertEqual(report["eligible_tree_counts_by_language"], {"en": 1})
        self.assertEqual(report["message_whitespace_word_count_by_language"]["en"], 9)
        self.assertEqual(report["eligible_assistant_target_whitespace_word_count_by_language"]["en"], 6)
        self.assertEqual(report["pii_pattern_match_counts"]["email"], 1)
        self.assertEqual(report["training_eligibility"], "NOT_APPROVED")
        self.assertNotIn("person@example.org", json.dumps(report))

    def test_excludes_deleted_and_synthetic_nodes_from_eligible_targets(self):
        tree = {
            "message_tree_id": "tree-2",
            "prompt": {
                "message_id": "user-2",
                "role": "prompter",
                "lang": "en",
                "text": "Hello",
                "replies": [{
                    "message_id": "assistant-2",
                    "role": "assistant",
                    "lang": "en",
                    "text": "Deleted response",
                    "deleted": True,
                    "replies": [],
                }],
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "oasst.jsonl.gz"
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(tree) + "\n")
            report = audit_archive(archive)

        self.assertEqual(report["eligible_assistant_targets_by_language"], {})
        self.assertEqual(report["counts"]["deleted_messages"], 1)
        self.assertEqual(report["training_status"], "NOT_TRAINED")


if __name__ == "__main__":
    unittest.main()
