import unittest

from adgi.native_corpus_residual_split import assign_components_residual_aware


class NativeCorpusResidualSplitTests(unittest.TestCase):
    def test_equal_components_recover_exact_target_counts(self):
        components = [{"component_id": f"c-{i:03d}", "document_count": 5} for i in range(100)]
        result = assign_components_residual_aware(components)
        self.assertEqual(result["actual_documents"], {"train": 400, "validation": 50, "test": 50})
        for residual in result["residual_documents"].values():
            self.assertAlmostEqual(residual, 0.0, places=10)
        self.assertTrue(result["all_splits_populated"])

    def test_exactly_three_components_can_seed_all_partitions(self):
        result = assign_components_residual_aware([
            {"component_id": "large", "document_count": 80},
            {"component_id": "medium", "document_count": 10},
            {"component_id": "small", "document_count": 10},
        ])
        self.assertEqual(set(result["actual_documents"]), {"train", "validation", "test"})
        self.assertTrue(all(value > 0 for value in result["actual_documents"].values()))
        self.assertEqual(result["component_assignments"]["large"], "train")
        self.assertEqual(len(set(result["component_assignments"].values())), 3)

    def test_largest_first_residual_allocation_is_deterministic(self):
        components = [{"component_id": f"c-{i:03d}", "document_count": n}
                      for i, n in enumerate([50, 30, 20] + [1] * 100)]
        forward = assign_components_residual_aware(components, train_fraction=0.75, validation_fraction=0.1)
        reverse = assign_components_residual_aware(reversed(components), train_fraction=0.75, validation_fraction=0.1)
        self.assertEqual(forward, reverse)
        self.assertEqual(sum(forward["actual_documents"].values()), 200)
        self.assertTrue(forward["all_splits_populated"])
        self.assertEqual(len(forward["component_assignments"]), len(components))

    def test_oversized_component_is_reported_not_split(self):
        components = [{"component_id": "giant", "document_count": 900}] + [
            {"component_id": f"small-{i}", "document_count": 10} for i in range(20)
        ]
        result = assign_components_residual_aware(components, train_fraction=0.8, validation_fraction=0.1)
        self.assertEqual(result["component_assignments"]["giant"], "train")
        self.assertEqual(result["actual_documents"]["train"], 910)
        self.assertEqual(result["total_documents"], 1100)
        self.assertEqual(sum(result["actual_documents"].values()), 1100)
        self.assertEqual(len(result["component_assignments"]), 21)
        self.assertGreater(result["max_absolute_residual_fraction"], 0.01)

    def test_rejects_duplicate_or_invalid_components_and_fractions(self):
        with self.assertRaisesRegex(ValueError, "duplicate component_id"):
            assign_components_residual_aware([
                {"component_id": "same", "document_count": 1},
                {"component_id": "same", "document_count": 1},
                {"component_id": "third", "document_count": 1},
            ])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            assign_components_residual_aware([
                {"component_id": "a", "document_count": True},
                {"component_id": "b", "document_count": 1},
                {"component_id": "c", "document_count": 1},
            ])
        with self.assertRaisesRegex(ValueError, "sum to less than one"):
            assign_components_residual_aware(
                [{"component_id": str(i), "document_count": 1} for i in range(3)],
                train_fraction=0.8, validation_fraction=0.2,
            )

    def test_weighted_objective_tracks_document_and_byte_residuals(self):
        components = [
            {"component_id": "a", "document_count": 40, "byte_count": 4000},
            {"component_id": "b", "document_count": 30, "byte_count": 9000},
            {"component_id": "c", "document_count": 20, "byte_count": 2000},
            {"component_id": "d", "document_count": 10, "byte_count": 1000},
            {"component_id": "e", "document_count": 5, "byte_count": 7000},
            {"component_id": "f", "document_count": 5, "byte_count": 500},
        ]
        result = assign_components_residual_aware(components, byte_balance_weight=0.5)
        self.assertEqual(result["unit"], "documents_and_bytes")
        self.assertEqual(result["byte_balance_weight"], 0.5)
        self.assertEqual(sum(result["actual_documents"].values()), 110)
        self.assertEqual(sum(result["actual_bytes"].values()), 23500)
        self.assertEqual(len(result["component_assignments"]), len(components))
        self.assertGreaterEqual(result["max_absolute_byte_residual_fraction"], 0)

    def test_positive_byte_weight_requires_complete_byte_provenance(self):
        components = [
            {"component_id": "a", "document_count": 2, "byte_count": 10},
            {"component_id": "b", "document_count": 2},
            {"component_id": "c", "document_count": 2, "byte_count": 10},
        ]
        with self.assertRaisesRegex(ValueError, "every component or none"):
            assign_components_residual_aware(components, byte_balance_weight=0.5)
        with self.assertRaisesRegex(ValueError, "requires byte_count"):
            assign_components_residual_aware(
                [{"component_id": str(i), "document_count": 1} for i in range(3)],
                byte_balance_weight=0.5,
            )

    def test_weight_endpoints_and_invalid_weights(self):
        components = [
            {"component_id": "a", "document_count": 40, "byte_count": 4000},
            {"component_id": "b", "document_count": 30, "byte_count": 9000},
            {"component_id": "c", "document_count": 20, "byte_count": 2000},
            {"component_id": "d", "document_count": 10, "byte_count": 1000},
            {"component_id": "e", "document_count": 5, "byte_count": 7000},
            {"component_id": "f", "document_count": 5, "byte_count": 500},
        ]
        for weight in (0.0, 1.0):
            result = assign_components_residual_aware(
                components, byte_balance_weight=weight
            )
            self.assertEqual(sum(result["actual_documents"].values()), 110)
            self.assertEqual(sum(result["actual_bytes"].values()), 23500)
            self.assertEqual(result["byte_balance_weight"], weight)
            self.assertTrue(result["all_splits_populated"])
        for invalid in (True, False, float("nan"), float("inf"), -0.01, 1.01, "0.5"):
            with self.subTest(weight=invalid):
                with self.assertRaisesRegex(ValueError, "byte_balance_weight"):
                    assign_components_residual_aware(
                        components, byte_balance_weight=invalid
                    )

    def test_weighted_tie_break_is_deterministic_at_byte_only_endpoint(self):
        components = [
            {"component_id": f"c-{i}", "document_count": 1 + i, "byte_count": 1000 - 37 * i}
            for i in range(12)
        ]
        forward = assign_components_residual_aware(
            components, byte_balance_weight=1.0
        )
        reverse = assign_components_residual_aware(
            reversed(components), byte_balance_weight=1.0
        )
        self.assertEqual(forward, reverse)
        self.assertEqual(sum(forward["actual_bytes"].values()), 12 * 1000 - 37 * sum(range(12)))

    def test_refuses_to_split_fewer_than_three_indivisible_components(self):
        with self.assertRaisesRegex(ValueError, "at least three indivisible components"):
            assign_components_residual_aware([
                {"component_id": "a", "document_count": 100},
                {"component_id": "b", "document_count": 1},
            ])


if __name__ == "__main__":
    unittest.main()
