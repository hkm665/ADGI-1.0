import unittest

from scripts.audit_foundation_curriculum_quality import audit_curriculum


class FoundationCurriculumQualityAuditTests(unittest.TestCase):
    def test_detects_repeated_explanation_and_pitfall_templates(self):
        data = {"lessons": [
            {"id": "a", "domain": "python", "concept": "same", "explanation": "same",
             "pitfall": "generic pitfall", "practice": {"task_type": "explain", "question": "q",
             "expected_answer": "a"}},
            {"id": "b", "domain": "sql", "concept": "same", "explanation": "same",
             "pitfall": "generic pitfall", "practice": {"task_type": "explain", "question": "q2",
             "expected_answer": "a2"}},
        ]}
        report = audit_curriculum(data)
        codes = {item["code"] for item in report["issues"]}
        self.assertIn("explanation_duplicates_concept", codes)
        self.assertIn("repeated_pitfall_templates", codes)
        self.assertEqual(report["status"], "needs_revision")

    def test_missing_answer_is_error(self):
        report = audit_curriculum({"lessons": [
            {"id": "a", "domain": "python", "practice": {"task_type": "explain", "question": "q"}}
        ]})
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["missing_expected_answer_count"], 1)

    def test_clean_diverse_lessons_pass(self):
        lessons = []
        domains = ["python", "sql", "network", "javascript", "typescript", "c", "cpp", "java", "go", "rust", "linux", "http", "security", "git", "algorithms"]
        for i, domain in enumerate(domains):
            lessons.append({"id": str(i), "domain": domain, "concept": "concept " + str(i),
                            "explanation": "independent explanation " + str(i),
                            "pitfall": "distinct pitfall " + str(i),
                            "practice": {"task_type": "task-" + str(i), "question": "q",
                                         "expected_answer": "a"}})
        self.assertEqual(audit_curriculum({"lessons": lessons})["status"], "passed")


if __name__ == "__main__":
    unittest.main()
