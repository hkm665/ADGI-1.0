import csv
import tempfile
import unittest
from pathlib import Path

from scripts.audit_cedd_communication_corpus import EXPECTED_FILES, audit_cedd


def metadata_key(relative_path):
    parts = relative_path.split("/")
    return "/".join(parts[:-1] + [parts[-1][:-4].upper()])


class CEDDCommunicationAuditTests(unittest.TestCase):
    def test_counts_conversations_turns_and_privacy_patterns_without_exporting_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "README.md").write_text("CC BY-SA 4.0; see source terms.", encoding="utf-8")
            for relative in EXPECTED_FILES:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")

            sample = root / "EN/AMI/train.txt"
            sample.write_text(
                "[speaker001:] hello there\n"
                "[speaker002:] hi person@example.org\n\n"
                "[speaker001:] how are you?\n"
                "[speaker002:] fine\n",
                encoding="utf-8",
            )
            metadata_path = root / "EN/metadata.csv"
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            with metadata_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["dataset", "language", "conversations", "turns", "words"])
                writer.writeheader()
                for relative in EXPECTED_FILES:
                    key = metadata_key(relative)
                    if relative == "EN/AMI/train.txt":
                        row = {"conversations": 2, "turns": 4, "words": 8}
                    else:
                        row = {"conversations": 0, "turns": 0, "words": 0}
                    writer.writerow({"dataset": key, "language": "en", **row})

            report = audit_cedd(root)

        self.assertEqual(report["aggregate"]["conversation_count"], 2)
        self.assertEqual(report["aggregate"]["turn_count"], 4)
        self.assertEqual(report["aggregate"]["whitespace_word_count"], 8)
        self.assertEqual(report["files"]["EN/AMI/train.txt"]["quality_and_privacy_pattern_counts"]["pii_email_pattern_matches"], 1)
        self.assertTrue(report["all_file_structure_counts_match_published_metadata"])
        self.assertEqual(report["files"]["EN/AMI/train.txt"]["speaker_label_count"], 2)
        self.assertEqual(report["files"]["EN/AMI/train.txt"]["turn_character_quantiles"]["p50"], 11)
        self.assertEqual(report["files"]["EN/AMI/train.txt"]["turn_character_quantiles"]["p90"], 20)
        self.assertEqual(report["files"]["EN/AMI/train.txt"]["conversation_turn_quantiles"]["p50"], 2)
        self.assertEqual(report["files"]["EN/AMI/train.txt"]["anonymized_speaker_label_count"], 2)
        self.assertEqual(report["training_eligibility"], "NOT_APPROVED")
        self.assertNotIn("person@example.org", str(report))
        self.assertNotIn("speaker001", str(report))


if __name__ == "__main__":
    unittest.main()
