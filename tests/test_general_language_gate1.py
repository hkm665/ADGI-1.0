import unittest

from scripts.validate_general_language_gate1 import CATEGORIES, validate_cases


def case(case_id, language, category, split="dev", tree_id=None, review="approved"):
    return {
        "case_id": case_id,
        "language": language,
        "category": category,
        "split": split,
        "tree_id": tree_id or case_id,
        "prompt_turns": [{"role": "user", "content": "question"}],
        "expected_behavior": "Answer the question accurately and completely.",
        "source": {
            "dataset": "adgi-authored-test-fixture",
            "source_id": case_id,
            "rights_status": "approved_for_evaluation",
        },
        "human_review": {"status": review},
    }


class Gate1BenchmarkContractTests(unittest.TestCase):
    def test_accepts_complete_bilingual_minimum_fixture(self):
        rows = []
        for language in ("zh", "en"):
            for index, category in enumerate(sorted(CATEGORIES)):
                split = "dev" if index % 2 == 0 else "test"
                rows.append(case(f"{language}-{category}", language, category, split=split))
        result = validate_cases(rows, min_per_language=1, min_per_category=1)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["language_counts"], {"en": len(CATEGORIES), "zh": len(CATEGORIES)})

    def test_rejects_tree_leakage_between_dev_and_test(self):
        rows = [
            case("dev-case", "zh", "short_turn", split="dev", tree_id="shared-tree"),
            case("test-case", "en", "short_turn", split="test", tree_id="shared-tree"),
        ]
        result = validate_cases(rows, min_per_language=1, min_per_category=1,
                                require_human_review=False)
        self.assertTrue(any("crosses dev/test" in error for error in result["errors"]))

    def test_rejects_unapproved_source_rights(self):
        row = case("case-1", "zh", "short_turn")
        row["source"]["rights_status"] = "unknown"
        result = validate_cases([row], min_per_language=1, min_per_category=1)
        self.assertTrue(any("rights are not approved" in error for error in result["errors"]))

    def test_rejects_unreviewed_case_by_default(self):
        row = case("case-1", "zh", "short_turn", review="pending")
        result = validate_cases([row], min_per_language=1, min_per_category=1)
        self.assertTrue(any("human review is not approved" in error for error in result["errors"]))

    def test_rejects_duplicate_case_ids_and_bad_turn_order(self):
        first = case("same-id", "zh", "short_turn")
        second = case("same-id", "en", "short_turn")
        second["prompt_turns"] = [
            {"role": "assistant", "content": "bad prefix"},
            {"role": "user", "content": "question"},
        ]
        result = validate_cases([first, second], min_per_language=1, min_per_category=1)
        self.assertTrue(any("duplicate case_id" in error for error in result["errors"]))
        self.assertTrue(any("prompt must alternate" in error for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
