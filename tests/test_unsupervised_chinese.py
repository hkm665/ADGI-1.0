import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adgi.runtime import run_workflow
from adgi.unsupervised_chinese import (ChineseLearningError, train_raw_chinese,
    segment_raw_chinese, distributional_neighbors)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = json.loads((ROOT / "examples/chinese_raw/seed.json").read_text(encoding="utf-8"))


class UnsupervisedChineseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_raw_chinese(CORPUS)

    def test_learns_without_gold_segmentation(self):
        self.assertEqual(self.model["status"], "learned")
        self.assertFalse(self.model["provenance"]["segmentation_supervision"])
        self.assertFalse(self.model["provenance"]["external_dictionary_used"])
        self.assertGreater(len(self.model["vocabulary"]), 0)

    def test_raw_text_segmentation(self):
        result = segment_raw_chinese("机器学习能够处理自然语言", self.model)
        self.assertEqual(result["status"], "segmented")
        self.assertEqual("".join(result["tokens"]), "机器学习能够处理自然语言")

    def test_unknown_text_is_preserved(self):
        result = segment_raw_chinese("量子计算很有趣", self.model)
        self.assertEqual("".join(result["tokens"]), "量子计算很有趣")
        self.assertGreater(result["unknown_token_count"], 0)

    def test_feature_neighbors_are_not_claimed_as_synonyms(self):
        word = next(iter(self.model["vocabulary"]))
        result = distributional_neighbors(word, self.model)
        self.assertIn("warning", result)
        self.assertEqual(result["status"], "insufficient_context_model")

    def test_unknown_neighbor_query_abstains(self):
        self.assertEqual(distributional_neighbors("不存在词", self.model)["status"], "unknown")

    def test_rejects_too_small_corpus(self):
        with self.assertRaises(ChineseLearningError):
            train_raw_chinese({"sentences": ["你好"]})

    def test_unified_runtime_learning_and_segmentation(self):
        workflow = {"schema_version": 1, "name": "raw-zh-runtime", "tasks": [
            {"id": "learn-and-segment", "type": "unsupervised_chinese_learning_and_segmentation",
             "input": {"corpus": CORPUS, "text": "机器学习能够处理自然语言"}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="raw-zh-runtime")
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["tasks"][0]["output"]["status"], "completed")
        self.assertEqual(report["tasks"][0]["output"]["segmentation"]["status"], "segmented")

    def test_cli_train_and_segment(self):
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.json"
            train = subprocess.run([sys.executable, "-m", "adgi", "learn-zh", "train",
                                    "examples/chinese_raw/seed.json", "--output", str(model_path)],
                                   cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(train.returncode, 0, msg=train.stdout + train.stderr)
            segment = subprocess.run([sys.executable, "-m", "adgi", "learn-zh", "segment",
                                      str(model_path), "机器学习能够处理自然语言"],
                                     cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(segment.returncode, 0, msg=segment.stdout + segment.stderr)
            self.assertIn('"status": "segmented"', segment.stdout)


if __name__ == "__main__":
    unittest.main()
