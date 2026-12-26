import tempfile
import unittest
from pathlib import Path

from adgi.discovery import discover_with_sealed_protocol


class SealedDiscoveryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "variables": ["x"],
            "observations": [
                {"id": "tr1", "state": {"x": "0"}, "value": "1", "source": "train"},
                {"id": "tr2", "state": {"x": "1"}, "value": "3", "source": "train"},
                {"id": "tr3", "state": {"x": "2"}, "value": "5", "source": "train"},
                {"id": "va1", "state": {"x": "3"}, "value": "7", "source": "validation"},
                {"id": "se1", "state": {"x": "4"}, "value": "9", "source": "sealed"},
            ],
        }
        self.train_ids = ["tr1", "tr2", "tr3"]
        self.validation_ids = ["va1"]
        self.sealed_ids = ["se1"]

    def run_protocol(self, data, root, suffix):
        return discover_with_sealed_protocol(
            data, self.train_ids, self.validation_ids, self.sealed_ids,
            Path(root) / f"freeze-{suffix}.json", Path(root) / f"unseal-{suffix}.json",
            code_commit="cccccccccccccccccccccccccccccccccccccccc", max_features=1, max_candidates=50, max_depth=1,
        )

    def test_sealed_test_is_only_evaluated_after_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.run_protocol(self.data, temp, "a")
        self.assertEqual(result["status"], "sealed_test_passed")
        self.assertEqual(
            result["freeze_record"]["candidate_selection_observation_ids"],
            self.train_ids + self.validation_ids,
        )
        self.assertEqual(
            result["freeze_record"]["sealed_test_selection_isolation"],
            "GENERIC_FREEZE_CANNOT_PROVE_CALLER_DATAFLOW",
        )
        self.assertFalse(result["sealed_test_evaluation"]["used_for_candidate_selection"])
        self.assertEqual(result["sealed_test_evaluation"]["status"], "EVALUATED_NOT_USED_FOR_SELECTION")
        self.assertTrue(result["sealed_test_evaluation"]["candidate_order_preserved"])
        self.assertEqual(result["blindness_status"], "NOT_INDEPENDENTLY_BLINDED")

    def test_changing_sealed_values_does_not_change_frozen_candidate_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            baseline = self.run_protocol(self.data, temp, "a")
            changed_data = {**self.data, "observations": [
                dict(row, value="999") if row["id"] == "se1" else row
                for row in self.data["observations"]
            ]}
            changed = self.run_protocol(changed_data, temp, "b")
        self.assertEqual(baseline["candidate_manifest_sha256"], changed["candidate_manifest_sha256"])
        self.assertNotEqual(baseline["freeze_record"]["split_manifest_sha256"],
                            changed["freeze_record"]["split_manifest_sha256"])

    def test_sealed_rows_are_schema_validated_before_release(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = {**self.data, "observations": [
                dict(row, state={"unexpected": "1"}) if row["id"] == "se1" else row
                for row in self.data["observations"]
            ]}
            with self.assertRaises(ValueError):
                self.run_protocol(bad, temp, "bad-sealed-schema")

    def test_incomplete_candidate_manifest_does_not_consume_sealed_test(self):
        data = {
            "variables": ["x"],
            "observations": [
                {"id": "tr1", "state": {"x": "0"}, "value": "1", "source": "train"},
                {"id": "tr2", "state": {"x": "1"}, "value": "1", "source": "train"},
                {"id": "tr3", "state": {"x": "2"}, "value": "1", "source": "train"},
                {"id": "va1", "state": {"x": "3"}, "value": "1", "source": "validation"},
                {"id": "se1", "state": {"x": "4"}, "value": "1", "source": "sealed"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            freeze_path = Path(temp) / "freeze.json"
            unseal_path = Path(temp) / "unseal.json"
            result = discover_with_sealed_protocol(
                data, self.train_ids, self.validation_ids, self.sealed_ids,
                freeze_path, unseal_path,
                code_commit="cccccccccccccccccccccccccccccccccccccccc",
                max_features=1, max_candidates=1, max_depth=1,
            )
            self.assertEqual(result["status"], "sealed_test_blocked_incomplete_candidate_manifest")
            self.assertFalse(result["candidate_manifest_complete"])
            self.assertIsNone(result["unseal_record"])
            self.assertEqual(result["sealed_test_evaluation"]["status"],
                             "NOT_OPENED_INCOMPLETE_CANDIDATE_MANIFEST")
            self.assertTrue(freeze_path.exists())
            self.assertFalse(unseal_path.exists())

    def test_incomplete_search_without_candidates_does_not_consume_sealed_test(self):
        data = {
            "variables": ["x"],
            "observations": [
                {"id": "tr1", "state": {"x": "0"}, "value": "1", "source": "train"},
                {"id": "tr2", "state": {"x": "1"}, "value": "3", "source": "train"},
                {"id": "tr3", "state": {"x": "2"}, "value": "5", "source": "train"},
                {"id": "va1", "state": {"x": "3"}, "value": "7", "source": "validation"},
                {"id": "se1", "state": {"x": "4"}, "value": "9", "source": "sealed"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            freeze_path = Path(temp) / "freeze.json"
            unseal_path = Path(temp) / "unseal.json"
            result = discover_with_sealed_protocol(
                data, self.train_ids, self.validation_ids, self.sealed_ids,
                freeze_path, unseal_path,
                code_commit="cccccccccccccccccccccccccccccccccccccccc",
                max_features=1, max_candidates=1, max_depth=1,
            )
            self.assertEqual(result["status"], "search_incomplete_no_candidate")
            self.assertEqual(result["candidate_manifest"], [])
            self.assertIsNone(result["unseal_record"])
            self.assertFalse(unseal_path.exists())

    def test_sealed_release_requires_explicit_search_complete_contract(self):
        from unittest.mock import patch

        incomplete_but_otherwise_unflagged = {
            "status": "discovery_found_in_incomplete_search",
            "results": [{
                "features": ["x", "1"],
                "coefficients": {"x": "2", "1": "1"},
                "status": "unique_with_redundancy",
            }],
            "candidate_limit_reached": False,
            "candidate_manifest_truncated": False,
            "candidate_manifest_complete": True,
            "search_complete": False,
            "provenance": {
                "training_ids": self.train_ids,
                "holdout_ids": self.validation_ids,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            freeze_path = Path(temp) / "freeze-incomplete-contract.json"
            unseal_path = Path(temp) / "unseal-incomplete-contract.json"
            with patch("adgi.discovery.discover", return_value=incomplete_but_otherwise_unflagged):
                result = self.run_protocol(self.data, temp, "incomplete-contract")
            self.assertEqual(result["status"], "sealed_test_blocked_incomplete_candidate_manifest")
            self.assertFalse(result["candidate_manifest_complete"])
            self.assertIsNone(result["unseal_record"])
            self.assertFalse(unseal_path.exists())
            self.assertTrue(freeze_path.exists())

    def test_all_observations_must_belong_to_exactly_one_split(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                self.run_protocol({**self.data, "observations": self.data["observations"][:-1]}, temp, "a")


if __name__ == "__main__":
    unittest.main()
