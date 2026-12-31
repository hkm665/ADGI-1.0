import json
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_native_tokenizer_capacity import benchmark


class NativeTokenizerCapacityBenchmarkTests(unittest.TestCase):
    def test_benchmark_uses_full_training_split_and_reports_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {"id": f"doc-{index}", "text": f"Repeated language sample 中文 {index}."}
                for index in range(12)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            report = benchmark(
                str(corpus),
                vocab_sizes=[260, 280],
                seed=17,
                validation_fraction=0.25,
                max_eval_documents=3,
                min_frequency=2,
            )

        self.assertEqual(report["status"], "tokenizer_only_no_model_training")
        self.assertEqual(report["corpus"]["training_mode"], "full_training_partition_no_tokenizer_sample")
        self.assertEqual([item["requested_vocab_size"] for item in report["candidates"]], [260, 280])
        self.assertEqual(report["candidates"][0]["actual_vocab_size"], 260)
        self.assertEqual(report["candidates"][0]["validation"]["round_trip_rate"], 1.0)
        self.assertEqual(report["candidates"][1]["validation"]["round_trip_rate"], 1.0)
        self.assertGreater(report["candidates"][0]["train_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
