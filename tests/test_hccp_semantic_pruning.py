import unittest

from adgi.hccp_semantic_pruning import prepare_context_evidence


class HCCPSemanticPruningTests(unittest.TestCase):
    def test_exact_duplicates_are_collapsed_but_provenance_is_retained(self):
        result = prepare_context_evidence([
            {"id": "a", "text": "库存为 100。", "kind": "fact", "claim_key": "stock", "source": "turn-1"},
            {"id": "b", "text": " 库存为   100。 ", "kind": "fact", "claim_key": "stock", "source": "turn-2"},
        ])
        self.assertEqual([x["id"] for x in result["active_records"]], ["a"])
        self.assertEqual(result["exact_duplicate_count"], 1)
        self.assertEqual(result["lineage"][1]["duplicate_of"], "a")

    def test_identical_text_without_claim_scope_is_not_deduplicated(self):
        result = prepare_context_evidence([
            {"id": "a", "text": "已完成", "kind": "fact", "source": {"turn_id": "t1"}},
            {"id": "b", "text": "已完成", "kind": "fact", "source": {"turn_id": "t2"}},
        ])
        self.assertEqual([x["id"] for x in result["active_records"]], ["a", "b"])
        self.assertEqual(result["exact_duplicate_count"], 0)

    def test_correction_only_supersedes_explicitly_referenced_assertion(self):
        result = prepare_context_evidence([
            {"id": "old", "text": "库存为100", "kind": "fact", "claim_key": "stock"},
            {"id": "new", "text": "更正：库存为80", "kind": "correction",
             "claim_key": "stock", "supersedes": ["old"]},
        ])
        self.assertEqual([x["id"] for x in result["active_records"]], ["new"])
        self.assertEqual(result["lineage"][0]["state"], "superseded")
        self.assertEqual(result["lineage"][0]["superseded_by"], ["new"])

    def test_correcting_one_duplicate_alias_does_not_resurrect_the_other(self):
        result = prepare_context_evidence([
            {"id": "old-a", "text": "库存为100", "kind": "fact", "claim_key": "stock"},
            {"id": "old-b", "text": " 库存为100 ", "kind": "fact", "claim_key": "stock"},
            {"id": "new", "text": "库存为80", "kind": "correction",
             "claim_key": "stock", "supersedes": ["old-a"]},
        ])
        self.assertEqual([x["id"] for x in result["active_records"]], ["new"])
        self.assertEqual(result["lineage"][0]["state"], "superseded")
        self.assertEqual(result["lineage"][1]["state"], "superseded")

    def test_later_contradiction_is_not_assumed_to_be_a_correction(self):
        result = prepare_context_evidence([
            {"id": "old", "text": "库存为100", "kind": "fact", "claim_key": "stock"},
            {"id": "new", "text": "库存为80", "kind": "fact", "claim_key": "stock"},
        ])
        self.assertEqual([x["id"] for x in result["active_records"]], ["old", "new"])

    def test_unclassified_and_protected_records_cannot_be_budget_pruned(self):
        records = [
            {"id": "fact", "text": "f", "kind": "fact"},
            {"id": "unknown", "text": "u"},
            {"id": "optional", "text": "o", "kind": "background", "importance": 0.1},
        ]
        result = prepare_context_evidence(
            records, token_budget=2, token_counter=lambda value: 1,
        )
        self.assertEqual([x["id"] for x in result["active_records"]], ["fact", "unknown"])
        self.assertEqual(result["budget_omitted_count"], 1)

    def test_user_preference_is_protected_from_budget_pruning(self):
        result = prepare_context_evidence(
            [
                {"id": "pref", "text": "用户偏好中文回答", "kind": "user_preference"},
                {"id": "optional", "text": "背景补充", "kind": "background", "importance": 0.1},
            ],
            token_budget=1,
            token_counter=lambda value: 1,
        )
        self.assertEqual([x["id"] for x in result["active_records"]], ["pref"])
        self.assertEqual(result["budget_omitted_count"], 1)

    def test_budget_fails_closed_when_protected_evidence_does_not_fit(self):
        with self.assertRaisesRegex(ValueError, "protected/unclassified"):
            prepare_context_evidence(
                [{"id": "fact", "text": "important", "kind": "constraint"}],
                token_budget=1, token_counter=lambda value: 2,
            )

    def test_supersession_requires_same_claim_key_and_valid_reference(self):
        with self.assertRaisesRegex(ValueError, "same claim_key"):
            prepare_context_evidence([
                {"id": "a", "text": "A", "claim_key": "stock"},
                {"id": "b", "text": "B", "claim_key": "price", "supersedes": ["a"]},
            ])
        with self.assertRaisesRegex(ValueError, "unknown record"):
            prepare_context_evidence([
                {"id": "b", "text": "B", "supersedes": ["missing"]},
            ])

    def test_correction_kind_is_not_collapsed_into_identical_fact_text(self):
        result = prepare_context_evidence([
            {"id": "fact", "text": "库存为80", "kind": "fact", "claim_key": "stock"},
            {"id": "correction", "text": "库存为80", "kind": "correction",
             "claim_key": "stock", "supersedes": ["fact"]},
        ])
        self.assertEqual([x["id"] for x in result["active_records"]], ["correction"])

    def test_supersession_cycles_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "contains a cycle"):
            prepare_context_evidence([
                {"id": "a", "text": "A", "kind": "fact", "claim_key": "x",
                 "supersedes": ["b"]},
                {"id": "b", "text": "B", "kind": "correction", "claim_key": "x",
                 "supersedes": ["a"]},
            ])

    def test_supersession_requires_non_empty_claim_key(self):
        with self.assertRaisesRegex(ValueError, "non-empty claim_key"):
            prepare_context_evidence([
                {"id": "a", "text": "A", "kind": "fact"},
                {"id": "b", "text": "B", "kind": "correction",
                 "supersedes": ["a"]},
            ])

    def test_token_budget_requires_real_token_counter(self):
        with self.assertRaisesRegex(ValueError, "token_counter is required"):
            prepare_context_evidence(
                [{"id": "a", "text": "A"}], token_budget=10,
            )


if __name__ == "__main__":
    unittest.main()
