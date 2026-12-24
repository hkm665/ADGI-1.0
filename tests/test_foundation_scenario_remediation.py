import unittest

from scripts.build_foundation_scenario_remediation import build_remediation_queue


def row(rid, task="diagnose", difficulty="intermediate", acceptance="same generic text"):
    return {
        "id": rid,
        "task": {"type": task},
        "difficulty": difficulty,
        "verification": {"acceptance": acceptance},
    }


class ScenarioRemediationTests(unittest.TestCase):
    def test_flags_repeated_acceptance_uniform_task_and_difficulty_without_mutation(self):
        source = {"dataset": "tiny", "version": "1", "records": [row("a"), row("b")]}
        before = repr(source)
        result = build_remediation_queue(source)
        self.assertEqual(repr(source), before)
        self.assertEqual(result["remediation_item_count"], 2)
        for item in result["records"]:
            fields = {action["field"] for action in item["actions"]}
            self.assertEqual(fields, {"verification.acceptance", "task.type", "difficulty"})
            self.assertEqual(item["training_eligibility"], "not_approved")
        self.assertFalse(result["policy"]["difficulty_labels_changed"])
        self.assertFalse(result["policy"]["training_eligibility_granted"])

    def test_does_not_flag_diverse_records_without_repeated_acceptance(self):
        source = {"records": [
            row("a", "debug", "beginner", "criterion a"),
            row("b", "implement", "advanced", "criterion b"),
            row("c", "test", "expert", "criterion c"),
        ]}
        result = build_remediation_queue(source)
        self.assertEqual(result["remediation_item_count"], 0)
        self.assertTrue(all(x["remediation_status"] == "no_structural_remediation_flag" for x in result["records"]))

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            build_remediation_queue({"records": [row("x"), row("x")]})

    def test_missing_records_rejected(self):
        with self.assertRaises(ValueError):
            build_remediation_queue({})


if __name__ == "__main__":
    unittest.main()
