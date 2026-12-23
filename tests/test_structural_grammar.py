import json
from pathlib import Path
import unittest
import tempfile

from adgi.runtime import run_workflow
from adgi.structural_grammar import (
    StructuralGrammarError, induce_repair_grammar,
    parse_with_induced_grammar, evaluate_structural_generalization,
)

ROOT = Path(__file__).resolve().parents[1]


class StructuralGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = json.loads((ROOT / "examples/structural_discovery/alpha67_compositional_benchmark.json").read_text(encoding="utf-8"))
        cls.model = induce_repair_grammar(cls.dataset)

    def test_learns_rules_without_tree_or_span_supervision(self):
        self.assertGreaterEqual(len(self.model["rules"]), 6)
        self.assertEqual(self.model["training_supervision"], "raw token sequences only; span/label/tree fields are ignored")
        self.assertFalse(self.model["holdout_used_for_learning"])

    def test_training_does_not_read_holdout_gold(self):
        stripped = {"training": self.dataset["training"], "holdout": [{"id": r["id"], "tokens": r["tokens"], "gold_spans": [{"start": 0, "end": 999, "label": "poison"}]} for r in self.dataset["holdout"]]}
        model2 = induce_repair_grammar(stripped)
        self.assertEqual(model2["rules"], self.model["rules"])

    def test_recombination_of_learned_chunks_generalizes(self):
        report = evaluate_structural_generalization(self.dataset, self.model)
        self.assertEqual(report["examples"], 26)
        self.assertEqual(report["span_f1"], 1.0)
        self.assertEqual(report["exact_structure"], 1.0)
        self.assertFalse(report["gold_used_for_learning"])

    def test_hierarchy_parent_edges_are_valid(self):
        parsed = parse_with_induced_grammar(self.dataset["holdout"][0]["tokens"], self.model)
        by_id = {n["id"]: n for n in parsed["nodes"]}
        self.assertTrue(any(n["parent_id"] for n in parsed["nodes"]))
        for node in parsed["nodes"]:
            if node["parent_id"]:
                parent = by_id[node["parent_id"]]
                self.assertLessEqual(parent["start"], node["start"])
                self.assertLessEqual(node["end"], parent["end"])

    def test_unified_runtime_capability_executes(self):
        workflow = {"schema_version": 1, "name": "test-structural-discovery", "tasks": [
            {"id": "discover", "type": "unsupervised_repeated_subsequence_structural_discovery",
             "input": {"dataset": self.dataset}}]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="test-alpha67-structural")
        self.assertEqual(report["status"], "succeeded")
        output = report["tasks"][0]["output"]
        self.assertEqual(output["evaluation"]["exact_structure"], 1.0)

    def test_deterministic_model_fingerprint(self):
        model2 = induce_repair_grammar(self.dataset)
        self.assertEqual(self.model["fingerprint"], model2["fingerprint"])

    def test_duplicate_training_ids_rejected(self):
        bad = {"training": [self.dataset["training"][0], self.dataset["training"][0]], "holdout": []}
        with self.assertRaises(StructuralGrammarError): induce_repair_grammar(bad)

    def test_split_id_overlap_rejected(self):
        row = self.dataset["training"][0]
        bad = {"training": [row], "holdout": [{"id": row["id"], "tokens": ["x"]}]}
        with self.assertRaises(StructuralGrammarError): induce_repair_grammar(bad)

    def test_bad_tokens_rejected(self):
        with self.assertRaises(StructuralGrammarError): induce_repair_grammar({"training": [{"id": "x", "tokens": []}], "holdout": []})

    def test_reserved_nonterminal_namespace_rejected(self):
        with self.assertRaises(StructuralGrammarError):
            induce_repair_grammar({"training": [{"id": "x", "tokens": ["__ADGI_NONTERMINAL_0001__", "x"]}], "holdout": []})

    def test_non_binary_model_rule_rejected(self):
        bad = dict(self.model); bad["rules"] = {"R1": ["a"]}
        with self.assertRaises(StructuralGrammarError): parse_with_induced_grammar(["a"], bad)

    def test_cyclic_rule_dependency_rejected(self):
        import hashlib
        bad = {"schema_version": 1, "rules": {"R1": ["R1", "x"]}, "expansions": {"R1": ["x"]}}
        bad["fingerprint"] = hashlib.sha256(json.dumps(bad, sort_keys=True).encode()).hexdigest()
        with self.assertRaises(StructuralGrammarError): parse_with_induced_grammar(["x"], bad)

    def test_tampered_model_rejected(self):
        bad = json.loads(json.dumps(self.model))
        bad["rules"][next(iter(bad["rules"]))][0] = "tampered"
        with self.assertRaises(StructuralGrammarError): parse_with_induced_grammar(self.dataset["holdout"][0]["tokens"], bad)

    def test_unseen_input_returns_unknown(self):
        parsed = parse_with_induced_grammar(["never", "seen", "tokens"], self.model)
        self.assertEqual(parsed["status"], "unknown")
        self.assertEqual(parsed["nodes"], [])

    def test_holdout_requires_gold_for_evaluation(self):
        with self.assertRaises(StructuralGrammarError): evaluate_structural_generalization({"holdout": [{"id": "x", "tokens": ["a"]}]}, self.model)

    def test_max_rule_limit_is_enforced(self):
        with self.assertRaises(StructuralGrammarError): induce_repair_grammar(self.dataset, max_rules=99999)

    def test_expansion_is_bounded(self):
        with self.assertRaises(StructuralGrammarError): induce_repair_grammar(self.dataset, max_expansion_tokens=1)

    def test_holdout_text_never_enters_model_fingerprint(self):
        altered = json.loads(json.dumps(self.dataset))
        for row in altered["holdout"]: row["gold_spans"] = []
        model2 = induce_repair_grammar(altered)
        self.assertEqual(self.model["fingerprint"], model2["fingerprint"])

    def test_raw_training_fields_only_are_used(self):
        altered = json.loads(json.dumps(self.dataset))
        for row in altered["training"]:
            row["spans"] = [{"start": 0, "end": 999, "label": "leak"}]
            row["tree"] = {"this": "must be ignored"}
        model2 = induce_repair_grammar(altered)
        self.assertEqual(self.model["rules"], model2["rules"])


if __name__ == "__main__": unittest.main()
