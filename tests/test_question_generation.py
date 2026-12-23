import unittest
from adgi.question_generation import generate_relation_questions

class QuestionGenerationTests(unittest.TestCase):
    def setUp(self):
        self.data = {"variables": ["x", "y", "z"], "relations": [
            {"id": "sum", "coefficients": {"x": 1, "y": 1}, "constant": 10},
            {"id": "diff", "coefficients": {"x": 1, "y": -1}, "constant": 2},
            {"id": "link", "coefficients": {"z": 1, "x": -1}, "constant": 0}]}

    def test_generates_determined_values_with_proofs(self):
        result = generate_relation_questions(self.data)
        by_id = {q["id"]: q for q in result["questions"]}
        self.assertEqual(by_id["determine_x"]["answer"], "6")
        self.assertEqual(by_id["determine_y"]["answer"], "4")
        self.assertEqual(by_id["determine_z"]["answer"], "6")
        self.assertTrue(by_id["determine_x"]["proof"])

    def test_marks_underdetermined_variable(self):
        data = {"variables": ["x", "y"], "relations": [
            {"id": "sum", "coefficients": {"x": 1, "y": 1}, "constant": 10}]}
        result = generate_relation_questions(data)
        by_id = {q["id"]: q for q in result["questions"]}
        self.assertEqual(by_id["determine_x"]["answer_status"], "not_determined_by_current_relations")
        self.assertEqual(by_id["determine_x_sum_y"]["answer"], "10")

    def test_detects_redundant_relation(self):
        data = {"variables": ["x", "y"], "relations": [
            {"id": "a", "coefficients": {"x": 1}, "constant": 3},
            {"id": "duplicate_a", "coefficients": {"x": 1}, "constant": 3},
            {"id": "b", "coefficients": {"y": 1}, "constant": 4}]}
        result = generate_relation_questions(data)
        redundant = {x["relation_id"]: x["redundant_given_others"] for x in result["redundancy_analysis"]}
        self.assertTrue(redundant["a"])
        self.assertTrue(redundant["duplicate_a"])
        self.assertFalse(redundant["b"])

    def test_inconsistent_set_does_not_generate_answers(self):
        data = {"variables": ["x"], "relations": [
            {"id": "a", "coefficients": {"x": 1}, "constant": 1},
            {"id": "b", "coefficients": {"x": 1}, "constant": 2}]}
        result = generate_relation_questions(data)
        self.assertEqual(result["status"], "inconsistent_relation_set")
        self.assertEqual(result["questions"], [])

if __name__ == "__main__":
    unittest.main()
