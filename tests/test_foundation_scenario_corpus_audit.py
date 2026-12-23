import unittest

from scripts.audit_foundation_scenario_corpus import audit_scenario_corpus


def row(rid, *, prompt=None, difficulty="L2", acceptance="specific pass condition"):
    return {
        "id": rid, "domain": "Python", "scenario": "A unique production incident " + rid,
        "context": "A detailed context for " + rid,
        "task": {"type": "diagnose" if rid.endswith("1") else "repair", "prompt": prompt or "Investigate failure " + rid},
        "expected_solution": "A distinct reference solution for " + rid,
        "pitfalls": ["Do not assume the shared state update is atomic."],
        "verification": {"method": "Run a reproducible test for " + rid, "acceptance": acceptance},
        "learning_objective": "resource lifecycle " + rid,
        "difficulty": difficulty,
        "provenance": {"authoring": "ADGI-original-human-authored-scenario", "license": "CC0-1.0",
                       "third_party_text": False, "review_status": "needs_domain_expert_review"},
        "split": "train_candidate",
    }


class FoundationScenarioCorpusAuditTests(unittest.TestCase):
    def test_detects_repeated_acceptance_and_narrow_difficulty(self):
        data = {"records": [
            row("case-1", difficulty="intermediate", acceptance="generic acceptance"),
            row("case-2", difficulty="intermediate", acceptance="generic acceptance"),
            row("case-3", difficulty="intermediate", acceptance="generic acceptance"),
        ]}
        report = audit_scenario_corpus(data)
        codes = {item["code"] for item in report["issues"]}
        self.assertIn("boilerplate_acceptance_text", codes)
        self.assertIn("difficulty_ladder_too_narrow", codes)
        self.assertEqual(report["status"], "needs_revision")

    def test_detects_duplicate_prompts_as_errors(self):
        data = {"records": [row("case-1", prompt="Same prompt"), row("case-2", prompt="Same prompt")]}
        report = audit_scenario_corpus(data)
        self.assertEqual(report["status"], "failed")
        self.assertIn("duplicate_task_prompt", {item["code"] for item in report["issues"]})

    def test_reports_review_and_verification_as_pending_not_passed(self):
        report = audit_scenario_corpus({"records": [row("case-1"), row("case-2", difficulty="L3")]})
        codes = {item["code"] for item in report["issues"]}
        self.assertIn("expert_review_pending", codes)
        self.assertIn("independent_verification_pending", codes)
        self.assertNotEqual(report["status"], "passed")

    def test_accepts_legacy_singular_pitfall_and_counts_it(self):
        item = row("legacy-1")
        item["pitfall"] = "Do not swallow the transaction failure."
        del item["pitfalls"]
        report = audit_scenario_corpus({"records": [item]})
        self.assertEqual(report["pitfall_occurrence_count"], 1)
        self.assertEqual(report["unique_pitfall_count"], 1)
        self.assertNotIn("missing_pitfall_or_pitfalls",
                         {issue["code"] for issue in report["issues"]})

    def test_missing_pitfalls_is_an_error_not_zero(self):
        item = row("missing-1")
        del item["pitfalls"]
        report = audit_scenario_corpus({"records": [item]})
        self.assertEqual(report["status"], "failed")
        self.assertIn("missing_pitfall_or_pitfalls",
                      {issue["code"] for issue in report["issues"]})

    def test_plural_pitfalls_are_all_counted(self):
        item = row("plural-1")
        item["pitfalls"] = ["Race condition", "Lost update"]
        report = audit_scenario_corpus({"records": [item]})
        self.assertEqual(report["pitfall_occurrence_count"], 2)
        self.assertEqual(report["unique_pitfall_count"], 2)

    def test_rejects_non_array_dataset(self):
        with self.assertRaises(ValueError):
            audit_scenario_corpus({"lessons": []})


if __name__ == "__main__":
    unittest.main()
