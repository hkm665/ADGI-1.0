import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

from adgi.induced_language_grounding import train_induced_language_model
from adgi.natural_language import NaturalLanguageError, interpret_raw_chinese

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "examples/language_grounding_zh/annotated_seed.json").read_text(encoding="utf-8"))


class NaturalLanguageIngressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_induced_language_model(DATA)

    def test_raw_unsegmented_text_reaches_semantic_graph(self):
        report = interpret_raw_chinese("小吴买了报纸。", self.model)
        self.assertEqual(report["status"], "interpreted")
        self.assertEqual(report["sentence_count"], 1)
        graph = report["semantic_graphs"][0]
        roles = {edge["role"]: next(node["value"] for node in graph["nodes"] if node["id"] == edge["target"])
                 for edge in graph["edges"]}
        self.assertEqual(roles["agent"], "小吴")
        self.assertEqual(roles["action"], "买了")
        self.assertEqual(roles["patient"], "报纸")
        self.assertFalse(report["state_mutated"])

    def test_multiple_sentences_keep_offsets_and_partial_unknowns(self):
        report = interpret_raw_chinese("小吴买了报纸。未知结构无法解析。", self.model)
        self.assertEqual(report["status"], "partially_interpreted")
        self.assertEqual(report["sentence_count"], 2)
        first = report["sentences"][0]
        second = report["sentences"][1]
        self.assertEqual(report["normalized_text"][first["start"]:first["end"]], first["text"])
        self.assertEqual(report["normalized_text"][second["start"]:second["end"]], second["text"])
        self.assertEqual(len(report["semantic_graphs"]), 1)

    def test_clause_local_negation_survives_raw_text_ingress(self):
        report = interpret_raw_chinese("小吴买了报纸，而且没有买杂志。", self.model)
        self.assertEqual(report["status"], "interpreted")
        clauses = report["sentences"][0]["semantic_clauses"]
        self.assertEqual(len(clauses), 2)
        self.assertFalse(clauses[0]["semantic_graph"]["nodes"][-1].get("polarity") is False)
        self.assertTrue(clauses[1]["semantic_graph"]["nodes"][-1].get("polarity") is False)
        roles = {edge["role"]: next(node["value"] for node in clauses[1]["semantic_graph"]["nodes"] if node["id"] == edge["target"])
                 for edge in clauses[1]["semantic_graph"]["edges"]}
        self.assertEqual(roles["agent"], "小吴")
        self.assertTrue(clauses[1]["semantic_graph"]["nodes"][-1]["actor_resolution"]["inferred"])

    def test_question_and_request_are_not_asserted_facts(self):
        question = interpret_raw_chinese("小吴买了报纸吗？", self.model)
        self.assertEqual(question["sentences"][0]["speech_act"], "question")
        request = interpret_raw_chinese("请小吴买了报纸。", self.model)
        self.assertEqual(request["sentences"][0]["speech_act"], "request_or_instruction")
        for report in (question, request):
            for graph in report["semantic_graphs"]:
                proposition = next(node for node in graph["nodes"] if node["type"] == "proposition")
                self.assertFalse(proposition["asserted"])
                self.assertEqual(proposition["truth_condition"], "not_asserted")
            self.assertEqual(report["state_delta"], [])

    def test_multiple_clauses_are_not_flattened_into_one_event(self):
        report = interpret_raw_chinese("小吴买了报纸，而且小王买了杂志。", self.model)
        self.assertEqual(report["status"], "interpreted")
        self.assertEqual(len(report["semantic_graphs"]), 2)
        self.assertEqual([x["value"] for x in report["semantic_graphs"][0]["nodes"] if x["type"] == "entity"][0], "小吴")
        self.assertEqual([x["value"] for x in report["semantic_graphs"][1]["nodes"] if x["type"] == "entity"][0], "小王")

    def test_recipient_role_is_preserved_in_semantic_graph(self):
        report = interpret_raw_chinese("小红给小明一个杯子。", self.model)
        if report["status"] == "interpreted":
            roles = {edge["role"]: next(node["value"] for node in report["semantic_graphs"][0]["nodes"] if node["id"] == edge["target"])
                     for edge in report["semantic_graphs"][0]["edges"]}
            self.assertEqual(roles["recipient"], "小明")

    def test_unicode_normalization_and_blank_input_contract(self):
        report = interpret_raw_chinese("  小吴买了报纸。  ", self.model)
        self.assertEqual(report["normalized_text"], "小吴买了报纸。")
        with self.assertRaises(NaturalLanguageError):
            interpret_raw_chinese("   ", self.model)

    def test_input_size_and_model_validation(self):
        with self.assertRaises(NaturalLanguageError):
            interpret_raw_chinese("甲" * 20001, self.model)
        with self.assertRaises(NaturalLanguageError):
            interpret_raw_chinese("小吴买了报纸", {})

    def test_cli_accepts_raw_text_without_pre_tokenization(self):
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.json"
            output_path = Path(temp) / "report.json"
            model_path.write_text(json.dumps(self.model, ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "adgi", "nl-zh", str(model_path), "小吴买了报纸。", "--output", str(output_path)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "interpreted")
            self.assertEqual(report["semantic_graphs"][0]["kind"], "event_proposition")


if __name__ == "__main__":
    unittest.main()
