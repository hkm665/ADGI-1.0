import tempfile
import unittest
from pathlib import Path

from adgi.structure_competition import compete_model_structures_with_sealed_protocol


class StructureCompetitionSealedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {"variables": ["x"], "models": []}
        self.train = [
            {"id": "tr1", "state": {"x": "0"}, "value": "1", "source": "train"},
            {"id": "tr2", "state": {"x": "1"}, "value": "3", "source": "train"},
            {"id": "tr3", "state": {"x": "2"}, "value": "5", "source": "train"},
        ]
        self.validation = [
            {"id": "va1", "state": {"x": "3"}, "value": "7", "source": "validation"},
        ]
        self.sealed = [
            {"id": "se1", "state": {"x": "4"}, "value": "9", "source": "sealed"},
        ]

    def run_protocol(self, root, suffix, sealed=None, max_candidates=100):
        return compete_model_structures_with_sealed_protocol(
            self.dataset, self.train, self.validation, sealed or self.sealed,
            Path(root) / f"freeze-{suffix}.json",
            Path(root) / f"unseal-{suffix}.json",
            code_commit="cccccccccccccccccccccccccccccccccccccccc",
            max_joint_edits=1, max_candidates=max_candidates,
            include_piecewise=False, max_piecewise_candidates=0,
        )

    def test_sealed_test_is_report_only_after_complete_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.run_protocol(temp, "a")
        self.assertEqual(result["status"], "sealed_test_all_frozen_candidates_passed")
        self.assertTrue(result["candidate_manifest_complete"])
        self.assertEqual(result["freeze_record"]["candidate_selection_observation_ids"],
                         ["tr1", "tr2", "tr3", "va1"])
        self.assertEqual(result["sealed_test_evaluation"]["status"], "EVALUATED_NOT_USED_FOR_SELECTION")
        self.assertFalse(result["sealed_test_evaluation"]["used_for_candidate_selection"])
        self.assertFalse(result["sealed_test_evaluation"]["used_to_reorder_candidates"])
        self.assertTrue(result["sealed_test_evaluation"]["candidate_order_preserved"])
        self.assertEqual(result["blindness_status"], "NOT_INDEPENDENTLY_BLINDED")

    def test_sealed_value_change_does_not_change_frozen_candidate_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            baseline = self.run_protocol(temp, "a")
            changed = self.run_protocol(
                temp, "b",
                sealed=[{"id": "se1", "state": {"x": "4"}, "value": "999", "source": "sealed"}],
            )
        self.assertEqual(baseline["candidate_manifest_sha256"], changed["candidate_manifest_sha256"])
        self.assertNotEqual(
            baseline["sealed_test_evaluation"]["candidate_results"],
            changed["sealed_test_evaluation"]["candidate_results"],
        )

    def test_incomplete_candidate_generation_blocks_sealed_test(self):
        train = [
            {"id": "tr1", "state": {"x": "0"}, "value": "1", "source": "train"},
            {"id": "tr2", "state": {"x": "1"}, "value": "1", "source": "train"},
            {"id": "tr3", "state": {"x": "2"}, "value": "1", "source": "train"},
        ]
        validation = [{"id": "va1", "state": {"x": "3"}, "value": "1", "source": "validation"}]
        with tempfile.TemporaryDirectory() as temp:
            result = compete_model_structures_with_sealed_protocol(
                self.dataset, train, validation, self.sealed,
                Path(temp) / "freeze.json", Path(temp) / "unseal.json",
                code_commit="cccccccccccccccccccccccccccccccccccccccc",
                max_candidates=1, include_piecewise=False, max_piecewise_candidates=0,
            )
            self.assertEqual(result["status"], "sealed_test_blocked_incomplete_candidate_manifest")
            self.assertFalse(result["candidate_manifest_complete"])
            self.assertIsNone(result["unseal_record"])
            self.assertFalse((Path(temp) / "unseal.json").exists())

    def test_incomplete_search_without_validation_survivor_does_not_unseal(self):
        with tempfile.TemporaryDirectory() as temp:
            result = compete_model_structures_with_sealed_protocol(
                self.dataset, self.train, self.validation, self.sealed,
                Path(temp) / "freeze.json", Path(temp) / "unseal.json",
                code_commit="cccccccccccccccccccccccccccccccccccccccc",
                max_candidates=1, include_piecewise=False, max_piecewise_candidates=0,
            )
            self.assertEqual(result["status"], "search_incomplete_no_validation_survivor")
            self.assertEqual(result["candidate_manifest"], [])
            self.assertIsNone(result["unseal_record"])
            self.assertFalse((Path(temp) / "unseal.json").exists())


if __name__ == "__main__":
    unittest.main()
