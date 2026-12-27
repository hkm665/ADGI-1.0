import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_topical_chat_communication_corpus import EXPECTED_FILES, audit_topical_chat


class TopicalChatCommunicationAuditTests(unittest.TestCase):
    def test_aggregate_audit_does_not_export_text_or_identifiers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "README.md").write_text("Topical-Chat test README", encoding="utf-8")
            (root / "DATALICENSE").write_text("Community Data License Agreement — Sharing 1.0", encoding="utf-8")
            for relative in EXPECTED_FILES:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")

            conversation = {
                "content": [
                    {"agent": "agent_1", "message": "Hello person@example.org", "sentiment": "Curious", "turn_rating": "Good"},
                    {"agent": "agent_2", "message": "Hi there", "sentiment": "Positive", "turn_rating": "Good"},
                ],
                "conversation_rating": {"agent_1": "Good", "agent_2": "Excellent"},
            }
            (root / "conversations/train.json").write_text(
                json.dumps({"private-conversation-id-1": conversation}), encoding="utf-8"
            )
            (root / "conversations/valid_freq.json").write_text(
                json.dumps({"private-conversation-id-2": conversation}), encoding="utf-8"
            )

            report = audit_topical_chat(root)

        self.assertEqual(report["aggregate"]["conversation_count"], 2)
        self.assertEqual(report["aggregate"]["utterance_count"], 4)
        self.assertEqual(report["aggregate"]["privacy_pattern_match_counts"]["email"], 2)
        self.assertEqual(report["aggregate"]["role_message_counts"]["agent_1"], 2)
        self.assertEqual(report["exact_duplicate_conversation_count"], 1)
        self.assertEqual(report["cross_split_conversation_id_overlap_count"], 0)
        self.assertFalse(report["matches_published_aggregate_counts"])
        self.assertEqual(report["training_eligibility"], "NOT_APPROVED")
        self.assertEqual(report["training_status"], "NOT_TRAINED")
        serialized = json.dumps(report)
        self.assertNotIn("person@example.org", serialized)
        self.assertNotIn("private-conversation-id", serialized)
        self.assertNotIn("Hello", serialized)


if __name__ == "__main__":
    unittest.main()
