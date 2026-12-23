import copy
import json
import unittest
from pathlib import Path

from adgi.induced_language_grounding import InductionError, revise_induced_language_model

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "examples/language_grounding_zh/annotated_seed.json").read_text(encoding="utf-8"))


class LanguageRevisionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = copy.deepcopy(DATA)
        self.feedback = [{"id": "feedback-001", "text": "小赵买了书",
                          "construction": "simple",
                          "spans": [{"start": 0, "end": 2, "label": "ACTOR"},
                                    {"start": 2, "end": 4, "label": "ACTION"},
                                    {"start": 4, "end": 5, "label": "OBJECT"}]}]

    def test_feedback_trains_candidate_without_touching_holdout_or_source(self):
        original = copy.deepcopy(self.dataset)
        result = revise_induced_language_model(self.dataset, self.feedback, epochs=4)
        self.assertIn("feedback-001", result["candidate_model"]["training_ids"])
        self.assertEqual(result["candidate_model"]["holdout_ids"], result["holdout_ids"])
        self.assertTrue(result["holdout_unchanged"])
        self.assertFalse(result["holdout_used_for_learning"])
        self.assertFalse(result["automatic_promotion"])
        self.assertEqual(self.dataset, original)
        self.assertEqual(result["training_count_after"], result["training_count_before"] + 1)

    def test_feedback_cannot_leak_exact_holdout_text_into_training(self):
        holdout = self.dataset["holdout"][0]
        feedback = [{"id": "new-id", "text": holdout["text"], "spans": holdout["spans"]}]
        with self.assertRaisesRegex(InductionError, "overlaps the immutable holdout"):
            revise_induced_language_model(self.dataset, feedback, epochs=2)

    def test_feedback_id_must_not_collide_with_existing_split(self):
        feedback = [{"id": self.dataset["training"][0]["id"], "text": "小赵买了书",
                     "spans": [{"start": 0, "end": 2, "label": "ACTOR"}]}]
        with self.assertRaisesRegex(InductionError, "collide"):
            revise_induced_language_model(self.dataset, feedback, epochs=2)

    def test_feedback_requires_explicit_stable_ids(self):
        feedback = [{"text": "小赵买了书",
                     "spans": [{"start": 0, "end": 2, "label": "ACTOR"}]}]
        with self.assertRaisesRegex(InductionError, "explicit non-empty id"):
            revise_induced_language_model(self.dataset, feedback, epochs=2)

    def test_promotion_requires_improvement_and_zero_regression(self):
        result = revise_induced_language_model(self.dataset, self.feedback, epochs=4)
        comparisons = result["metric_comparisons"]
        expected = (result["holdout_unchanged"] and bool(comparisons)
                    and all(x["non_regressed"] for x in comparisons)
                    and any(x["improved"] for x in comparisons))
        self.assertEqual(result["promotion_eligible"], expected)
        self.assertEqual(result["status"], "candidate_promotable" if expected else "candidate_not_promotable")


if __name__ == "__main__":
    unittest.main()
