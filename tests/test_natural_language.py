import copy
import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

from adgi.induced_language_grounding import train_induced_language_model
from adgi.induced_action_models import train_action_models
from adgi.natural_language import (NaturalLanguageError, interpret_raw_chinese,
                                   interpret_and_predict_raw_chinese)

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "examples/language_grounding_zh/annotated_seed.json").read_text(encoding="utf-8"))
ACTION_DATA = json.loads((ROOT / "examples/action_induction_zh/buy_action_observations.json").read_text(encoding="utf-8"))


class NaturalLanguageIngressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_induced_language_model(DATA)
        action_data = json.loads(json.dumps(ACTION_DATA, ensure_ascii=False))
        for i, (actor, obj) in enumerate([("小明", "电脑"), ("小华", "手机"), ("小李", "相机"), ("小王", "茶"), ("小陈", "书")]):
            facts = [{"predicate": "available", "subject": obj}]
            action_data["training"].append({"id": f"blocked-extra-{i}", "utterance": f"{actor}买了{obj}",
                                            "outcome": "blocked", "before": {"facts": facts}, "after": {"facts": facts}})
        cls.action_model = train_action_models(action_data, cls.model)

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
        self.assertTrue(clauses[1]["semantic_graph"]["actor_resolution"]["inferred"])

    def test_question_and_request_are_not_asserted_facts(self):
        question = interpret_raw_chinese("小吴买了报纸吗？", self.model)
        self.assertEqual(question["sentences"][0]["speech_act"], "question")
        request = interpret_raw_chinese("请小吴买了报纸。", self.model)
        self.assertEqual(request["sentences"][0]["speech_act"], "request_or_instruction")
        for report in (question, request):
            for graph in report["semantic_graphs"]:
                proposition = next(node for node in graph["nodes"] if node["type"] == "proposition")
                self.assertFalse(graph["asserted"])
                self.assertEqual(graph["truth_condition"], "not_asserted")
            self.assertEqual(report["state_delta"], [])

    def test_multiple_clauses_are_not_flattened_into_one_event(self):
        report = interpret_raw_chinese("小吴买了报纸。小王买了杂志。", self.model)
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

    def test_raw_text_to_semantic_graph_to_grounded_world_prediction(self):
        state = {"facts": [{"predicate": "has_funds", "subject": "小吴"},
                           {"predicate": "available", "subject": "报纸"}]}
        report = interpret_and_predict_raw_chinese("小吴买了报纸。", self.model, self.action_model, state=state)
        self.assertEqual(report["status"], "conditional_predictions")
        prediction = report["event_predictions"][0]
        self.assertEqual(prediction["status"], "conditional_prediction")
        self.assertEqual(prediction["proposed_delta"]["add"],
                         [{"predicate": "owns", "subject": "小吴", "object": "报纸"}])
        self.assertEqual(report["state_before"], state)
        self.assertEqual(report["state_after"], state)
        self.assertEqual(report["state_delta"], [])
        self.assertFalse(report["state_mutated"])

    def test_negated_clause_cannot_trigger_positive_effect_prediction(self):
        state = {"facts": [{"predicate": "has_funds", "subject": "小吴"},
                           {"predicate": "available", "subject": "杂志"}]}
        report = interpret_and_predict_raw_chinese(
            "小吴买了报纸，而且没有买杂志。", self.model, self.action_model, state=state)
        self.assertEqual(len(report["event_predictions"]), 2)
        self.assertEqual(report["event_predictions"][1]["status"], "negated_event_not_supported")
        self.assertEqual(report["event_predictions"][1]["proposed_delta"], [])
        self.assertFalse(report["state_mutated"])

    def test_questions_and_requests_do_not_enter_asserted_world_model(self):
        state = {"facts": []}
        for text in ("小吴买了报纸吗？", "请小吴买了报纸。"):
            report = interpret_and_predict_raw_chinese(text, self.model, self.action_model, state=state)
            self.assertTrue(all(x["status"] == "not_asserted" for x in report["event_predictions"]))
            self.assertEqual(report["proposed_deltas"], [])
            self.assertFalse(report["state_mutated"])

    def test_multi_sentence_predictions_keep_independent_source_links(self):
        state = {"facts": [{"predicate": "has_funds", "subject": "小吴"},
                           {"predicate": "available", "subject": "报纸"},
                           {"predicate": "has_funds", "subject": "小林"},
                           {"predicate": "available", "subject": "茶"}]}
        report = interpret_and_predict_raw_chinese(
            "小吴买了报纸。小林买了茶。", self.model, self.action_model, state=state)
        self.assertEqual(len(report["event_predictions"]), 2)
        self.assertEqual([x["status"] for x in report["event_predictions"]],
                         ["conditional_prediction", "conditional_prediction"])
        self.assertEqual([x["roles"]["actor"] for x in report["event_predictions"]], ["小吴", "小林"])
        self.assertFalse(report["state_mutated"])

    def test_world_zh_cli_runs_the_full_raw_language_grounding_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            language_path = Path(temp) / "language.json"
            action_path = Path(temp) / "actions.json"
            state_path = Path(temp) / "state.json"
            output_path = Path(temp) / "report.json"
            language_path.write_text(json.dumps(self.model, ensure_ascii=False), encoding="utf-8")
            action_path.write_text(json.dumps(self.action_model, ensure_ascii=False), encoding="utf-8")
            state = {"facts": [{"predicate": "has_funds", "subject": "小吴"},
                               {"predicate": "available", "subject": "报纸"}]}
            state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "adgi", "world-zh", "小吴买了报纸。",
                 "--language-model", str(language_path), "--action-model", str(action_path),
                 "--state", str(state_path), "--output", str(output_path)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "conditional_predictions")
            self.assertFalse(report["state_mutated"])
            self.assertEqual(json.loads(state_path.read_text(encoding="utf-8")), state)

    def test_cross_sentence_pronouns_resolve_to_unique_role_compatible_antecedents(self):
        data = copy.deepcopy(DATA)
        data["training"].extend([
            {"id": "coref-actor-1", "text": "他送了它",
             "spans": [{"start": 0, "end": 1, "label": "ACTOR"},
                       {"start": 1, "end": 3, "label": "ACTION"},
                       {"start": 3, "end": 4, "label": "OBJECT"}]},
            {"id": "coref-actor-2", "text": "她送了它",
             "spans": [{"start": 0, "end": 1, "label": "ACTOR"},
                       {"start": 1, "end": 3, "label": "ACTION"},
                       {"start": 3, "end": 4, "label": "OBJECT"}]},
        ])
        model = train_induced_language_model(data)
        report = interpret_raw_chinese("小吴买了报纸。他送了它。", model)
        self.assertEqual(report["status"], "interpreted")
        second = report["sentences"][1]["semantic_clauses"][0]["semantic_graph"]
        roles = {edge["role"]: next(node for node in second["nodes"] if node["id"] == edge["target"])
                 for edge in second["edges"]}
        self.assertEqual(roles["agent"]["value"], "小吴")
        self.assertEqual(roles["agent"]["surface_form"], "他")
        self.assertEqual(roles["patient"]["value"], "报纸")
        self.assertEqual(roles["patient"]["surface_form"], "它")
        self.assertEqual(second["coreference"]["resolved_count"], 2)
        self.assertEqual(report["discourse"]["status"], "resolved")
        self.assertEqual(len(report["discourse"]["entity_chains"]), 2)
        resolved = [item for item in report["discourse"]["mentions"] if item["status"] == "resolved"]
        self.assertEqual([item["antecedent_source_offset"] for item in resolved], [0, 4])
        self.assertEqual([item["mention_source_offset"] for item in resolved], [7, 10])

    def test_resolved_discourse_entities_feed_the_world_action_model(self):
        data = copy.deepcopy(DATA)
        data["training"].append(
            {"id": "coref-action", "text": "他买了它",
             "spans": [{"start": 0, "end": 1, "label": "ACTOR"},
                       {"start": 1, "end": 3, "label": "ACTION"},
                       {"start": 3, "end": 4, "label": "OBJECT"}]})
        model = train_induced_language_model(data)
        state = {"facts": [{"predicate": "has_funds", "subject": "小吴"},
                           {"predicate": "available", "subject": "报纸"}]}
        report = interpret_and_predict_raw_chinese(
            "小吴买了报纸。他买了它。", model, self.action_model, state=state)
        self.assertEqual(len(report["event_predictions"]), 2)
        second = report["event_predictions"][1]
        self.assertEqual(second["roles"]["actor"], "小吴")
        self.assertEqual(second["roles"]["object"], "报纸")
        self.assertEqual(second["status"], "conditional_prediction")
        self.assertEqual(report["state_before"], state)
        self.assertEqual(report["state_after"], state)
        self.assertEqual(report["state_delta"], [])
        self.assertFalse(report["state_mutated"])

    def test_coreference_abstains_when_multiple_antecedents_exist(self):
        data = copy.deepcopy(DATA)
        data["training"].append(
            {"id": "coref-actor-ambiguous", "text": "他送了它",
             "spans": [{"start": 0, "end": 1, "label": "ACTOR"},
                       {"start": 1, "end": 3, "label": "ACTION"},
                       {"start": 3, "end": 4, "label": "OBJECT"}]})
        model = train_induced_language_model(data)
        report = interpret_raw_chinese("小吴买了报纸。小林买了杂志。他送了它。", model)
        third = report["sentences"][2]["semantic_clauses"][0]["semantic_graph"]
        self.assertEqual(third["coreference"]["unresolved_count"], 2)
        self.assertEqual(third["coreference"]["mentions"][0]["reason"], "multiple_compatible_antecedents")
        self.assertEqual(third["coreference"]["mentions"][1]["reason"], "multiple_compatible_antecedents")
        self.assertEqual(report["discourse"]["status"], "unresolved")

    def test_plural_and_reflexive_pronouns_are_not_misclassified_as_named_entities(self):
        data = copy.deepcopy(DATA)
        data["training"].append(
            {"id": "coref-plural", "text": "他们买了它们",
             "spans": [{"start": 0, "end": 2, "label": "ACTOR"},
                       {"start": 2, "end": 4, "label": "ACTION"},
                       {"start": 4, "end": 6, "label": "OBJECT"}]})
        model = train_induced_language_model(data)
        report = interpret_raw_chinese("小吴买了报纸。他们买了它们。", model)
        second = report["sentences"][1]["semantic_clauses"][0]["semantic_graph"]
        self.assertEqual(second["coreference"]["unresolved_count"], 2)
        self.assertEqual([item["reason"] for item in second["coreference"]["mentions"]],
                         ["unsupported_pronoun_form", "unsupported_pronoun_form"])
        self.assertEqual(len(report["discourse"]["entity_chains"]), 2)

    def test_coreference_does_not_use_question_or_request_as_antecedent(self):
        data = copy.deepcopy(DATA)
        data["training"].append(
            {"id": "coref-actor-nonasserted", "text": "他送了它",
             "spans": [{"start": 0, "end": 1, "label": "ACTOR"},
                       {"start": 1, "end": 3, "label": "ACTION"},
                       {"start": 3, "end": 4, "label": "OBJECT"}]})
        model = train_induced_language_model(data)
        report = interpret_raw_chinese("小吴买了报纸吗？他送了它。", model)
        second = report["sentences"][1]["semantic_clauses"][0]["semantic_graph"]
        self.assertEqual(second["coreference"]["unresolved_count"], 2)
        self.assertEqual(second["coreference"]["mentions"][0]["reason"], "no_compatible_antecedent")
        self.assertEqual(second["coreference"]["mentions"][1]["reason"], "no_compatible_antecedent")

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
