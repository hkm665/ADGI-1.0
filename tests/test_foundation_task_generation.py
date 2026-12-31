import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adgi.foundation_task_generation import generate_lesson_task_candidates


class FoundationTaskGenerationTests(unittest.TestCase):
    def lesson(self, **overrides):
        row = {
            "id": "ADV-001", "domain": "python", "topic": "object_model",
            "title": "Object identity and mutability", "concept": "Names bind to objects.",
            "level": "L2", "split": "train",
            "provenance": {"kind": "ADGI_originally_authored", "license": "CC0-1.0",
                           "third_party_text_included": False, "reuse_allowed": True,
                           "license_evidence_url": "https://example.invalid/declarations/cc0"},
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
        self.assertTrue(first["license"]["reuse_allowed"])
        self.assertEqual(first["review"]["status"], "pending")
        self.assertEqual(first["verification"]["status"], "not_run")
        self.assertEqual(first["split_family"], "lesson-family:ADV-001")

    def test_train_only_seed_is_split_by_lesson_family_before_augmentation(self):
        lessons = []
        for i in range(1, 80):
            lesson = self.lesson(id=f"ADV-{i:03d}")
            lesson["practice"] = [
                {"task_type": "explain", "question": f"Explain object identity for case {i}.",
                 "expected_answer": f"Case {i}: identity is whether names reference the same object."},
                {"task_type": "apply_and_verify", "question": f"Design a repeated-call test for case {i}.",
                 "expected_answer": f"Case {i}: call twice and assert state does not leak."},
            ]
            lessons.append(lesson)
        first = generate_lesson_task_candidates(
            {"lessons": lessons}, source_url="https://example.invalid/curriculum.json")
        second = generate_lesson_task_candidates(
            {"lessons": lessons}, source_url="https://example.invalid/curriculum.json")
        self.assertEqual(first["split_counts"], second["split_counts"])
        self.assertEqual(first["split_assignment_method"], "stable_sha256_lesson_family_split_v2")
        self.assertTrue(all(first["split_counts"][name] > 0 for name in ("train", "validation", "sealed_test")))
        self.assertTrue(all(row["split_assignment_method"] == "stable_sha256_lesson_family_split_v2"
                            for row in first["candidates"]))
        self.assertTrue(all(first["candidates"][i]["split"] == first["candidates"][i + 1]["split"]
                            for i in range(0, len(first["candidates"]), 2)))

    def test_maps_holdout_to_sealed_test(self):
        result = generate_lesson_task_candidates(
            {"lessons": [self.lesson(split="holdout")]},
            source_url="https://example.invalid/curriculum.json",
        )
        self.assertEqual(result["candidates"][0]["split"], "sealed_test")

    def test_adapts_legacy_seed_lesson_shape(self):
        lesson = {
            "id": "TF-001", "domain": "python", "topic": "syntax_control",
            "title": "Python syntax", "concept": "Indentation defines blocks.",
            "level": "foundation", "split": "train",
            "source": {"kind": "originally_authored_curriculum", "license": "CC0-1.0",
                       "third_party_text_included": False, "reuse_allowed": True,
                       "license_evidence_url": "https://example.invalid/declarations/cc0"},
            "practice": {"task_type": "concept_application", "question": "Why use return?",
                         "expected_answer": "Return sends a value to the caller."},
        }
        result = generate_lesson_task_candidates(
            {"lessons": [lesson]}, source_url="https://example.invalid/seed.json")
        self.assertEqual(result["candidate_count"], 1)
        self.assertTrue(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertEqual(result["candidates"][0]["source_split"], "train")

    def test_unknown_license_is_not_promoted(self):
        provenance = {"kind": "external", "license": "NOASSERTION",
                      "third_party_text_included": True}
        result = generate_lesson_task_candidates(
            {"lessons": [self.lesson(provenance=provenance)]},
            source_url="https://example.invalid/curriculum.json",
        )
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])

    def test_cli_writes_jsonl_candidates_and_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            curriculum_path = root / "curriculum.json"
            output_path = root / "candidates.jsonl"
            report_path = root / "report.json"
            curriculum_path.write_text(json.dumps({"lessons": [self.lesson()]}), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "adgi.foundation_task_generation", str(curriculum_path),
                 "--source-url", "https://example.invalid/curriculum.json",
                 "--output", str(output_path), "--report", str(report_path)],
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(report["candidate_count"], 2)

    def test_task_hash_is_task_specific_and_duplicate_content_is_rejected(self):
        lesson = self.lesson()
        lesson["practice"] = [
            {"task_type": "explain", "question": "What is object identity?",
             "expected_answer": "Identity is whether two names reference the same object."},
            {"task_type": "explain", "question": "What is object identity?",
             "expected_answer": "Identity is whether two names reference the same object."},
        ]
        result = generate_lesson_task_candidates(
            {"lessons": [lesson]}, source_url="https://example.invalid/curriculum.json")
        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(result["rejected"][0]["reason"], "duplicate_task_content:ADV-001-TASK-01")
        self.assertEqual(len(result["candidates"][0]["provenance"]["content_hash"]), 64)
        self.assertNotEqual(result["candidates"][0]["provenance"]["content_hash"],
                            result["candidates"][0]["provenance"]["lesson_sha256"])

    def test_identical_task_across_lessons_is_rejected(self):
        first = self.lesson(id="ADV-001")
        second = self.lesson(id="ADV-002")
        first["practice"] = [{"task_type": "explain", "question": "Define idempotency.",
                              "expected_answer": "Repeating the operation has the same effect."}]
        second["practice"] = [{"task_type": "explain", "question": "Define idempotency.",
                               "expected_answer": "Repeating the operation has the same effect."}]
        result = generate_lesson_task_candidates(
            {"lessons": [first, second]}, source_url="https://example.invalid/curriculum.json")
        self.assertEqual(result["candidate_count"], 1)
        self.assertTrue(any("duplicate_task_content" in row["reason"] for row in result["rejected"]))

    def test_cc0_without_explicit_reuse_permission_is_quarantined(self):
        lesson = self.lesson()
        lesson["provenance"]["reuse_allowed"] = False
        result = generate_lesson_task_candidates(
            {"lessons": [lesson]}, source_url="https://example.invalid/curriculum.json")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")

    def test_cc0_without_record_license_evidence_is_not_approved(self):
        lesson = self.lesson()
        lesson["provenance"].pop("license_evidence_url", None)
        result = generate_lesson_task_candidates(
            {"lessons": [lesson]}, source_url="https://example.invalid/curriculum.json")
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertIsNone(result["candidates"][0]["license"]["evidence_url"])

    def test_generic_cc0_license_text_is_not_record_evidence(self):
        lesson = self.lesson()
        lesson["provenance"]["license_evidence_url"] = "https://creativecommons.org/publicdomain/zero/1.0/"
        result = generate_lesson_task_candidates(
            {"lessons": [lesson]}, source_url="https://example.invalid/curriculum.json")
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
