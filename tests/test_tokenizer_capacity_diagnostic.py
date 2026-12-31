import json
import tempfile
import unittest
from pathlib import Path

from scripts.diagnose_tokenizer_capacity import run_diagnostic


class TokenizerCapacityDiagnosticTests(unittest.TestCase):
    def test_vocab_comparison_fits_train_only_and_roundtrips_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "corpus.jsonl"
            rows = []
            for i in range(20):
                text = (
                    f"中文自然语言对话样本第{i}条，天气和交通问题。"
                    if i % 2 == 0 else
                    f"English conversational sample {i}: weather and travel questions."
                )
                rows.append({"id": f"doc-{i}", "text": text * 3})
            data.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "report.json"
            report = run_diagnostic(
                str(data), str(output), vocab_sizes=[300, 320], sample_bytes=2048,
                seed=17, validation_fraction=0.2, seq_len=32,
            )
            self.assertEqual("train_only", report["tokenizer_fit_partition"])
            self.assertEqual(0, report["train_validation_document_id_overlap"])
            self.assertEqual(2, len(report["vocabularies"]))
            for result in report["vocabularies"]:
                self.assertEqual(0, result["validation_metrics_by_language"]["zh"]["strict_round_trip_failures"])
                self.assertEqual(0, result["validation_metrics_by_language"]["en"]["strict_round_trip_failures"])
                self.assertGreater(result["merge_count"], 0)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
