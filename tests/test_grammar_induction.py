import json, unittest
from pathlib import Path
from adgi.grammar_induction import GrammarInductionError, induce_sequence_grammar

class GrammarInductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/"examples"/"grammar_induction_seed.json"
        cls.data=json.loads(p.read_text(encoding="utf-8"))
    def test_induces_reusable_chunks_without_gold_structure(self):
        r=induce_sequence_grammar(self.data)
        self.assertEqual(r["status"],"passed")
        self.assertGreaterEqual(r["grammar"]["rules"].__len__(),1)
    def test_mdl_cost_reduces(self):
        r=induce_sequence_grammar(self.data)
        self.assertLess(r["training"]["mdl_cost_after"],r["training"]["mdl_cost_before"])
    def test_holdout_is_not_used_for_induction(self):
        a=induce_sequence_grammar(self.data)
        d=json.loads(json.dumps(self.data)); d["holdout"]=["totally unrelated unseen sequence"]
        b=induce_sequence_grammar(d)
        self.assertEqual(a["grammar"]["rules"],b["grammar"]["rules"])
    def test_holdout_reports_transfer_coverage(self):
        r=induce_sequence_grammar(self.data)
        self.assertEqual(r["holdout"]["sequence_count"],5)
        self.assertGreater(r["holdout"]["covered_sequence_count"],0)
    def test_no_repeated_patterns_does_not_invent_grammar(self):
        d={"training":["a b c","d e f"],"holdout":["g h i"]}
        self.assertEqual(induce_sequence_grammar(d)["status"],"no_compressible_grammar")
    def test_invalid_empty_training_rejected(self):
        with self.assertRaises(GrammarInductionError): induce_sequence_grammar({"training":[],"holdout":["a"]})
    def test_invalid_empty_sequence_rejected(self):
        with self.assertRaises(GrammarInductionError): induce_sequence_grammar({"training":["a b"],"holdout":[""]})
    def test_invalid_limits_rejected(self):
        d=json.loads(json.dumps(self.data)); d["max_rules"]=0
        with self.assertRaises(GrammarInductionError): induce_sequence_grammar(d)
    def test_list_token_input_supported(self):
        r=induce_sequence_grammar({"training":[["a","b","c"],["a","b","d"],["x","b","c"]],"holdout":[["a","b","z"]]})
        self.assertIn(r["status"],{"passed","no_compressible_grammar"})
    def test_assurance_states_distributional_limit(self):
        self.assertIn("not proven syntactic constituents",induce_sequence_grammar(self.data)["assurance"])
    def test_deterministic_rule_order(self):
        self.assertEqual(induce_sequence_grammar(self.data)["grammar"],induce_sequence_grammar(self.data)["grammar"])
    def test_unknown_tokens_are_retained_not_mapped(self):
        r=induce_sequence_grammar(self.data)
        self.assertIn("unknown",r["holdout"]["cases"][-1]["encoded"])

if __name__=="__main__": unittest.main()
