import unittest
from adgi.semantic_formation import (
    SemanticFormationError, evaluate_semantic_formation,
    learn_lexical_grounding, interpret_composition, propose_discriminating_probe,
)


class SemanticFormationTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "training": [
                {"utterance": "ka", "world_facts": ["color:red", "shape:circle", "place:left"]},
                {"utterance": "ka", "world_facts": ["color:red", "shape:square", "place:right"]},
                {"utterance": "zu", "world_facts": ["shape:circle", "color:blue", "place:right"]},
                {"utterance": "zu", "world_facts": ["shape:circle", "color:green", "place:left"]},
                {"utterance": "mi", "world_facts": ["place:left", "color:blue", "shape:triangle"]},
                {"utterance": "mi", "world_facts": ["place:left", "color:yellow", "shape:square"]},
            ],
            "compositional_holdout": [
                {"utterance": "ka zu", "expected_facts": ["color:red", "shape:circle"]},
                {"utterance": "ka mi", "expected_facts": ["color:red", "place:left"]},
                {"utterance": "zu mi", "expected_facts": ["shape:circle", "place:left"]},
                {"utterance": "ka unknown", "expected_facts": ["color:red"], "expected_status": "unknown"},
            ],
        }

    def test_learns_opaque_token_groundings_without_supplied_lexicon(self):
        result = learn_lexical_grounding(self.data)
        self.assertEqual(result["lexicon"]["ka"]["candidate_meanings"], ["color:red"])
        self.assertEqual(result["lexicon"]["zu"]["candidate_meanings"], ["shape:circle"])
        self.assertEqual(result["lexicon"]["mi"]["candidate_meanings"], ["place:left"])

    def test_compositional_holdout_uses_unseen_token_combinations(self):
        result = evaluate_semantic_formation(self.data)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["composition"]["accuracy"], 1.0)

    def test_unseen_token_remains_unknown(self):
        learned = learn_lexical_grounding(self.data)
        result = interpret_composition("ka no", learned)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["unknown_tokens"], ["no"])

    def test_ambiguous_token_is_not_forced_to_one_meaning(self):
        data = {"training": [
            {"utterance": "ra", "world_facts": ["f:a", "f:b"]},
            {"utterance": "ra", "world_facts": ["f:a", "f:b", "f:c"]},
        ]}
        learned = learn_lexical_grounding(data)
        self.assertEqual(learned["lexicon"]["ra"]["status"], "ambiguous")
        self.assertEqual(interpret_composition("ra", learned)["status"], "unknown")
        probe = propose_discriminating_probe(learned, "ra")
        self.assertEqual(probe["status"], "probe_proposed")

    def test_no_stable_intersection_is_insufficient_evidence(self):
        data = {"training": [
            {"utterance": "ra", "world_facts": ["f:a"]},
            {"utterance": "ra", "world_facts": ["f:b"]},
        ]}
        learned = learn_lexical_grounding(data)
        self.assertEqual(learned["lexicon"]["ra"]["status"], "insufficient_evidence")

    def test_rejects_malformed_world_observation(self):
        with self.assertRaises(SemanticFormationError):
            learn_lexical_grounding({"training": [{"utterance": "ka", "world_facts": []}]})

    def test_duplicate_tokens_rejected(self):
        with self.assertRaises(SemanticFormationError):
            learn_lexical_grounding({"training": [{"utterance": ["ka", "ka"], "world_facts": ["f:a"]}]})


if __name__ == "__main__":
    unittest.main()
