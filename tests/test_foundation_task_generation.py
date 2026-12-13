import unittest

from adgi.foundation_task_generation import generate_lesson_task_candidates


class FoundationTaskGenerationTests(unittest.TestCase):
    def lesson(self, **overrides):
        row = {
            "id": "ADV-001", "domain": "python", "topic": "object_model",
            "title": "Object identity and mutability", "concept": "Names bind to objects.",
            "level": "L2", "split": "train",
            "provenance": {"kind": "ADGI_originally_authored", "license": "CC0-1.0",
                           "third_party_text_included": False},
            "practice": [
                {"task_type": "explain", "question": "Why avoid mutable defaults?",
                 "expected_answer": "Defaults are created once at function definition."},
                {"task_type": "apply_and_verify", "question": "Design a repeated-call test.",
                 "expected_answer": "Call twice and assert state does not leak."},
            ],
            "verification": {"method": "run isolated Python tests"},
        }
        row.update(overrides)
        return row

    def test_extracts_tasks_without_promoting_review_or_verification(self):
        result = generate_lesson_task_candidates(
            {"version": "2.0", "lessons": [self.lesson()]},
            source_url="https://example.invalid/curriculum.json",
        )
        self.assertEqual(result["candidate_count"], 2)
        first = result["candidates"][0]
        self.assertEqual(first["license"]["status"], "approved_reuse")
        self.assertEqual(first["review"]["status"], "pending")
        self.assertEqual(first["verification"]["status"], "not_run")
        self.assertEqual(first["split_family"], "lesson-family:ADV-001")

    def test_maps_holdout_to_sealed_test(self):
        result = generate_lesson_task_candidates(
            {"lessons": [self.lesson(split="holdout")]},
            source_url="https://example.invalid/curriculum.json",
        )
        self.assertEqual(result["candidates"][0]["split"], "sealed_test")

    def test_unknown_license_is_not_promoted(self):
        provenance = {"kind": "external", "license": "NOASSERTION",
                      "third_party_text_included": True}
        result = generate_lesson_task_candidates(
            {"lessons": [self.lesson(provenance=provenance)]},
            source_url="https://example.invalid/curriculum.json",
        )
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")

    def test_requires_explicit_source_url(self):
        with self.assertRaises(ValueError):
            generate_lesson_task_candidates({"lessons": [self.lesson()]}, source_url="")

    def test_rejects_malformed_lesson(self):
        result = generate_lesson_task_candidates(
            {"lessons": [{"id": "broken"}]},
            source_url="https://example.invalid/curriculum.json",
        )
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["rejected_lesson_or_task_count"], 1)


if __name__ == "__main__":
    unittest.main()
