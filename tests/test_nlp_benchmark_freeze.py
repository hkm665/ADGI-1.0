import hashlib
import json
import unittest
from pathlib import Path

from scripts.evaluate_nlp_model import _load_cases


class FrozenNLPBenchmarkTests(unittest.TestCase):
    def test_dataset_matches_frozen_manifest_and_evaluator_contract(self):
        dataset_path = Path("benchmarks/nlp_understanding_cases.json")
        manifest_path = Path("benchmarks/nlp_understanding_cases.manifest.json")
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cases = dataset["cases"]
        self.assertEqual(len(cases), 30)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertEqual(manifest["case_count"], len(cases))
        self.assertEqual(manifest["dataset_sha256"], hashlib.sha256(dataset_path.read_bytes()).hexdigest())

        multi_turn = [case for case in cases if len(case["turns"]) > 1]
        self.assertEqual(manifest["multi_turn_case_count"], len(multi_turn))
        self.assertGreaterEqual(len(multi_turn), 8)
        self.assertTrue(all(len(case.get("per_turn_assertions", [])) == len(case["turns"]) for case in multi_turn))
        per_turn_assertion_count = sum(len(case.get("per_turn_assertions", [])) for case in cases)
        self.assertEqual(manifest["multi_turn_per_turn_assertion_count"], per_turn_assertion_count)

        # The frozen file must also pass the exact production benchmark loader,
        # not merely JSON parsing and digest checks.
        loaded_cases = _load_cases(dataset_path)
        self.assertEqual([case["id"] for case in loaded_cases], [case["id"] for case in cases])

        self.assertEqual(dataset["benchmark_governance"]["training_use"], "forbidden")
        self.assertEqual(dataset["benchmark_governance"]["annotation_status"], "author_written_assertions_not_independent_human_gold")


if __name__ == "__main__":
    unittest.main()
