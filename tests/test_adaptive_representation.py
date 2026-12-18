import unittest
from adgi.adaptive_representation import discover_adaptive_representation, discover_adaptive_with_sealed_protocol
from adgi.relation_reasoning import RelationReasoningError

class AdaptiveRepresentationTests(unittest.TestCase):
    def setUp(self):
        # y = (x+z)^2; holdout IDs are fixed before the search.
        rows=[]
        for i,(x,z) in enumerate([(0,1),(1,2),(2,1),(3,2),(4,1),(5,2)]):
            rows.append({"id":f"o{i}","state":{"x":x,"z":z},"value":(x+z)**2,"source":"synthetic"})
        self.data={"variables":["x","z"],"observations":rows,"holdout_ids":["o4","o5"]}


    def _three_way_data(self):
        return {
            "variables": ["x", "z"],
            "observations": self.data["observations"],
            "train_ids": ["o0", "o1", "o2", "o3"],
            "validation_ids": ["o4"],
            "sealed_test_ids": ["o5"],
        }

    def test_three_way_protocol_freezes_validation_survivors_before_sealed_test(self):
        import tempfile
        from pathlib import Path
        data = self._three_way_data()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = discover_adaptive_with_sealed_protocol(
                data, data["train_ids"], data["validation_ids"], data["sealed_test_ids"],
                root / "freeze.json", root / "unseal.json", "a" * 40,
                max_features=1, max_candidates=100,
            )
        self.assertIn(result["status"], {
            "sealed_test_all_frozen_candidates_passed",
            "sealed_test_mixed_results",
            "sealed_test_no_frozen_candidate_passed",
        })
        self.assertTrue(result["candidate_manifest_complete"])
        self.assertEqual(result["candidate_generation"]["training_observation_ids"], data["train_ids"])
        self.assertEqual(result["candidate_generation"]["holdout_observation_ids"], data["validation_ids"])
        self.assertEqual(result["sealed_test_evaluation"]["role"], "SEALED_TEST")
        self.assertFalse(result["sealed_test_evaluation"]["used_for_candidate_selection"])
        self.assertTrue(result["unseal_record"])
        self.assertEqual(result["blindness_status"], "NOT_INDEPENDENTLY_BLINDED")

    def test_sealed_values_cannot_change_candidate_manifest_or_order(self):
        import tempfile
        from pathlib import Path
        data_a = self._three_way_data()
        data_b = self._three_way_data()
        data_b["observations"] = [dict(row) for row in data_b["observations"]]
        for row in data_b["observations"]:
            if row["id"] == "o5":
                row["value"] = 999999
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            result_a = discover_adaptive_with_sealed_protocol(
                data_a, data_a["train_ids"], data_a["validation_ids"], data_a["sealed_test_ids"],
                Path(left) / "freeze.json", Path(left) / "unseal.json", "b" * 40,
                max_features=1, max_candidates=100,
            )
            result_b = discover_adaptive_with_sealed_protocol(
                data_b, data_b["train_ids"], data_b["validation_ids"], data_b["sealed_test_ids"],
                Path(right) / "freeze.json", Path(right) / "unseal.json", "b" * 40,
                max_features=1, max_candidates=100,
            )
        self.assertEqual(result_a["candidate_manifest"], result_b["candidate_manifest"])
        self.assertEqual(result_a["candidate_manifest_sha256"], result_b["candidate_manifest_sha256"])
        self.assertEqual(
            [item["candidate_id"] for item in result_a["sealed_test_evaluation"]["candidate_results"]],
            [item["candidate_id"] for item in result_b["sealed_test_evaluation"]["candidate_results"]],
        )
        self.assertNotEqual(
            result_a["sealed_test_evaluation"]["candidate_results"],
            result_b["sealed_test_evaluation"]["candidate_results"],
        )

    def test_incomplete_candidate_manifest_never_unseals(self):
        import tempfile
        from pathlib import Path
        data = self._three_way_data()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = discover_adaptive_with_sealed_protocol(
                data, data["train_ids"], data["validation_ids"], data["sealed_test_ids"],
                root / "freeze.json", root / "unseal.json", "c" * 40,
                max_features=1, max_candidates=1,
            )
            self.assertTrue((root / "freeze.json").exists())
            self.assertFalse((root / "unseal.json").exists())
        self.assertEqual(result["status"], "sealed_test_blocked_incomplete_candidate_manifest")
        self.assertIsNone(result["unseal_record"])

    def test_discovers_composite_square_sum(self):
        r=discover_adaptive_representation(self.data,max_features=1,max_candidates=100)
        self.assertEqual(r["status"],"adaptive_representation_survives")
        self.assertTrue(any("(x+z)^2" in x["generated_features"] for x in r["survivors"]))

    def test_holdout_ids_are_separated(self):
        r=discover_adaptive_representation(self.data,max_features=1)
        self.assertEqual(r["holdout_observation_ids"],["o4","o5"])
        self.assertNotIn("o4",r["training_observation_ids"])

    def test_ratio_zero_denominator_is_excluded(self):
        data={"variables":["x","z"],"observations":[
            {"id":"a","state":{"x":1,"z":0},"value":1,"source":"s"},
            {"id":"b","state":{"x":2,"z":1},"value":2,"source":"s"},
            {"id":"c","state":{"x":3,"z":0},"value":3,"source":"s"},
            {"id":"e","state":{"x":4,"z":2},"value":4,"source":"s"},
            {"id":"d","state":{"x":5,"z":3},"value":5,"source":"s"}],"holdout_ids":["d"]}
        r=discover_adaptive_representation(data,max_features=1)
        self.assertTrue(any("division_by_zero" in x["reason"] for x in r["excluded_features"]))

    def test_duplicate_observation_ids_rejected(self):
        d={**self.data,"observations":self.data["observations"]+[dict(self.data["observations"][0])]}
        with self.assertRaises(RelationReasoningError): discover_adaptive_representation(d)

    def test_invalid_holdout_rejected(self):
        d={**self.data,"holdout_ids":["missing"]}
        with self.assertRaises(RelationReasoningError): discover_adaptive_representation(d)

    def test_candidate_limit_validated(self):
        with self.assertRaises(RelationReasoningError): discover_adaptive_representation(self.data,max_candidates=0)

    def test_feature_priority_truncation_is_reported_as_incomplete(self):
        result = discover_adaptive_representation(
            self.data, max_features=1, max_candidates=1
        )
        self.assertTrue(result["feature_priority_truncated"])
        self.assertTrue(result["search_truncated"])
        self.assertFalse(result["search_complete"])
        self.assertEqual(result["full_candidate_space_size_before_feature_priority_limit"], 5)
        self.assertIn("in_incomplete_search", result["status"])

    def test_candidate_combination_budget_is_reported_as_incomplete(self):
        result = discover_adaptive_representation(
            self.data, max_features=2, max_candidates=6
        )
        self.assertFalse(result["feature_priority_truncated"])
        self.assertTrue(result["candidate_limit_reached"])
        self.assertFalse(result["search_complete"])
        self.assertGreater(result["candidate_space_size"], result["candidate_count"])

    def test_grammar_boundary_is_reported(self):
        r=discover_adaptive_representation(self.data,max_features=1)
        self.assertIn("square_of_pairwise_sum",r["grammar"]["operators"])
        self.assertTrue(any("finite" in x for x in r["limitations"]))

    def test_holdout_undefined_ratio_does_not_prune_candidate_grammar(self):
        rows = []
        for i, (x, z) in enumerate([(1, 1), (2, 1), (3, 2), (4, 1), (5, 0)]):
            rows.append({"id": f"r{i}", "state": {"x": x, "z": z},
                         "value": x * x, "source": "synthetic"})
        data = {"variables": ["x", "z"], "observations": rows, "holdout_ids": ["r4"]}
        result = discover_adaptive_representation(data, max_features=1, max_candidates=300)
        self.assertFalse(any(item["feature"] == "(x/z)" for item in result["excluded_features"]))
        self.assertTrue(any(item["feature"] == "(x/z)" for item in result["candidate_feature_signals"]))
        self.assertIn("holdout observations are never used", result["holdout_policy"])

if __name__=="__main__": unittest.main()
