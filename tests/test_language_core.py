import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adgi.language_core import LanguageCoreError, evaluate_language_core, interpret_language, train_language_core
from adgi.runtime import run_workflow

ROOT = Path(__file__).resolve().parents[1]
CORPUS = json.loads((ROOT / "examples/language_core_seed.json").read_text(encoding="utf-8"))


class LanguageCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate_language_core(CORPUS)
        cls.model = cls.report["model"]

    def test_end_to_end_training_and_all_predeclared_holdouts(self):
        self.assertEqual(self.report["status"], "passed")
        self.assertEqual(self.report["holdout"]["case_count"], 20)
        self.assertEqual(self.report["holdout"]["passed_count"], 20)

    def test_role_reversal_composes_on_unseen_sentence(self):
        result = interpret_language(self.model, "su dax ka", mode="event")
        self.assertEqual(result["status"], "interpreted")
        roles = {edge["role"]: next(n["value"] for n in result["semantic_graph"]["nodes"] if n["id"] == edge["target"])
                 for edge in result["semantic_graph"]["edges"]}
        self.assertEqual(roles, {"agent": "fox", "action": "chase", "patient": "cat"})

    def test_negation_is_composed_into_semantic_graph(self):
        result = interpret_language(self.model, "nu ka lom mi", mode="proposition")
        self.assertEqual(result["status"], "interpreted")
        proposition = next(n for n in result["semantic_graph"]["nodes"] if n["type"] == "proposition")
        self.assertFalse(proposition["polarity"])

    def test_lexical_composition_and_unknown_abstention(self):
        known = interpret_language(self.model, "ka zu", mode="lexical")
        unknown = interpret_language(self.model, "ka unknown", mode="lexical")
        self.assertEqual(set(known["meaning"]["predicted_facts"]), {"color:red", "shape:circle"})
        self.assertEqual(unknown["status"], "unknown")

    def test_binary_connective_uses_induced_truth_table(self):
        result = interpret_language(self.model, "mi dax su za ka dax mi", mode="binary",
                                    left_truth=False, right_truth=True)
        self.assertEqual(result["status"], "interpreted")
        self.assertTrue(result["meaning"]["result_truth"])

    def test_missing_corpus_section_rejected(self):
        with self.assertRaises(LanguageCoreError):
            train_language_core({"lexical": {}})

    def test_runtime_capability_training(self):
        workflow = {"schema_version": 1, "name": "language-core-runtime", "tasks": [
            {"id": "train", "type": "compositional_language_core_training",
             "claim": "train bounded compositional language core", "input": {"corpus": CORPUS}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="language-core-test")
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["tasks"][0]["output"]["status"], "passed")

    def test_cli_train_and_interpret(self):
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.json"
            train = subprocess.run([sys.executable, "-m", "adgi", "language-core", "train",
                                    "examples/language_core_seed.json", "--output", str(model_path)],
                                   cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(train.returncode, 0, msg=train.stdout + train.stderr)
            interpret = subprocess.run([sys.executable, "-m", "adgi", "language-core", "interpret",
                                        str(model_path), "nu ka lom mi", "--mode", "proposition"],
                                       cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(interpret.returncode, 0, msg=interpret.stdout + interpret.stderr)
            self.assertIn('"status": "interpreted"', interpret.stdout)


if __name__ == "__main__":
    unittest.main()
