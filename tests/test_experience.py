import json
import tempfile
import unittest
from pathlib import Path

from adgi.demo import build_jug_problem
from adgi.experience import ExperienceMemory, reconstruct_candidate
from adgi.models import Plan
from adgi.verifier import verify_plan


class ExperienceTests(unittest.TestCase):
    def test_verified_history_can_be_recalled_as_candidate(self):
        problem = build_jug_problem()
        sequence = ("fill_b", "pour_b_to_a", "empty_a", "pour_b_to_a", "fill_b", "pour_b_to_a")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            path.write_text(json.dumps({"plan": list(sequence), "verification": {"valid": True}}) + "\n", encoding="utf-8")
            recalled = ExperienceMemory(path).sequences(problem)
        self.assertEqual(recalled, [sequence])
        candidate = reconstruct_candidate(problem, recalled[0])
        self.assertIsNotNone(candidate)
        self.assertTrue(verify_plan(problem, candidate).valid)

    def test_unverified_or_unknown_operator_experience_is_not_recalled(self):
        problem = build_jug_problem()
        records = [
            {"plan": ["fill_b"], "verification": {"valid": False}},
            {"plan": ["invented_action"], "verification": {"valid": True}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            path.write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
            self.assertEqual(ExperienceMemory(path).sequences(problem), [])

    def test_recalled_sequence_is_rebuilt_from_current_initial_state(self):
        problem = build_jug_problem()
        candidate = reconstruct_candidate(problem, ("fill_b", "pour_b_to_a", "empty_a", "pour_b_to_a", "fill_b", "pour_b_to_a"))
        self.assertEqual(candidate.states[0], problem.initial)
        self.assertEqual(candidate.states[-1].values, (3, 4))


if __name__ == "__main__":
    unittest.main()
