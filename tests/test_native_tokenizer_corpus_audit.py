import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_native_tokenizer_corpus import audit_corpus


class NativeTokenizerCorpusAuditTests(unittest.TestCase):
    def test_zero_sample_budget_audits_the_full_training_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {"id": f"doc-{index}", "text": f"English and 中文 corpus record {index}"}
                for index in range(8)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows),
                encoding="utf-8",
            )
            report = audit_corpus(
                str(corpus),
                sample_bytes=0,
                seed=17,
                validation_fraction=0.25,
                diagnostic_vocab_size=270,
            )
        self.assertEqual(
            report["tokenizer_sample"]["sampling_mode"],
            "full_training_partition",
        )
        self.assertEqual(
            report["tokenizer_sample"]["actual_utf8_bytes"],
            report["source_inventory"]["train"]["utf8_bytes"],
        )
        self.assertEqual(
            report["tokenizer_sample"]["share_of_training_bytes"],
            1.0,
        )

    def test_reports_split_script_long_tail_and_sample_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = []
            for index in range(12):
                if index % 3 == 0:
                    text = f"用户你好，今天讨论自然语言模型和编码系统。编号{index}"
                elif index % 3 == 1:
                    text = f"Hello, today we discuss language models and encoding systems. Item {index}"
                else:
                    text = f"Привет, проверяем языковую модель и кодирование. Запись {index}"
                rows.append({"id": f"doc-{index}", "text": text})
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            report = audit_corpus(
                str(corpus),
                sample_bytes=1200,
                seed=17,
                validation_fraction=0.25,
                diagnostic_vocab_size=280,
            )

        self.assertEqual(report["status"], "corpus_diagnostics_only_no_model_training")
        self.assertEqual(report["source_inventory"]["document_count"], 12)
        self.assertGreater(report["source_inventory"]["all"]["script_codepoints"]["CJK"], 0)
        self.assertGreater(report["source_inventory"]["all"]["script_codepoints"]["LATIN"], 0)
        self.assertGreater(report["source_inventory"]["all"]["script_codepoints"]["CYRILLIC"], 0)
        self.assertGreater(report["source_inventory"]["all"]["unique_codepoints"], 0)
        self.assertGreater(report["source_inventory"]["all"]["hapax_codepoints"], 0)
        self.assertGreater(report["tokenizer_sample"]["actual_utf8_bytes"], 0)
        self.assertIn("sample_minus_train_share", report["tokenizer_sample"])
        self.assertEqual(
            report["legacy_tokenizer_diagnostic"]["purpose"].startswith("Historical"),
            True,
        )
        self.assertGreaterEqual(report["legacy_tokenizer_diagnostic"]["actual_vocab_size"], 260)
        self.assertGreater(report["legacy_tokenizer_diagnostic"]["validation"]["tokens_including_bos"], 0)


if __name__ == "__main__":
    unittest.main()
