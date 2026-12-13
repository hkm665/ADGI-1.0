import json
import tempfile
import unittest
from pathlib import Path

from adgi.experiment_protocol import (
    ExperimentProtocolError, build_split_manifest, freeze_experiment, unseal_sealed_test,
)


class ExperimentProtocolTests(unittest.TestCase):
    def setUp(self):
        self.train = [{"id": "tr1", "x": 1}, {"id": "tr2", "x": 2}]
        self.validation = [{"id": "va1", "x": 3}]
        self.sealed = [{"id": "se1", "x": 4}]

    def test_split_manifest_requires_disjoint_ids(self):
        manifest = build_split_manifest(self.train, self.validation, self.sealed)
        self.assertTrue(manifest["id_sets_pairwise_disjoint"])
        self.assertEqual(manifest["partitions"]["SEALED_TEST"]["count"], 1)
        with self.assertRaises(ExperimentProtocolError):
            build_split_manifest(self.train, [{"id": "tr1"}], self.sealed)

    def test_duplicate_ids_inside_partition_rejected(self):
        with self.assertRaises(ExperimentProtocolError):
            build_split_manifest([{"id": "x"}, {"id": "x"}], self.validation, self.sealed)

    def test_freeze_and_one_time_unseal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_split_manifest(self.train, self.validation, self.sealed)
            freeze = freeze_experiment(manifest, ["candidate-a"], {"budget": 100}, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                                       root / "freeze.json")
            self.assertEqual(freeze["blindness_status"], "NOT_INDEPENDENTLY_BLINDED")
            released, record = unseal_sealed_test(root / "freeze.json", self.train, self.validation,
                                                   self.sealed, root / "unseal.json", candidate_manifest=["candidate-a"], configuration={"budget": 100}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            self.assertEqual(released, self.sealed)
            self.assertEqual(record["release_status"], "UNSEALED_ONCE")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation,
                                   self.sealed, root / "unseal.json", candidate_manifest=["candidate-a"], configuration={"budget": 100}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")

    def test_modified_candidate_manifest_changes_freeze_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_split_manifest(self.train, self.validation, self.sealed)
            freeze_experiment(manifest, ["candidate-a"], {"budget": 100}, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                              root / "freeze.json")
            freeze = json.loads((root / "freeze.json").read_text())
            self.assertNotEqual(freeze["candidate_manifest_sha256"], "0" * 64)

    def test_candidate_configuration_and_commit_must_match_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_split_manifest(self.train, self.validation, self.sealed)
            freeze_experiment(manifest, ["candidate-a"], {"budget": 100}, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", root / "freeze.json")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation, self.sealed,
                                   root / "bad-candidate.json", candidate_manifest=["candidate-b"],
                                   configuration={"budget": 100}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation, self.sealed,
                                   root / "bad-config.json", candidate_manifest=["candidate-a"],
                                   configuration={"budget": 101}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation, self.sealed,
                                   root / "bad-commit.json", candidate_manifest=["candidate-a"],
                                   configuration={"budget": 100}, code_commit="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")

    def test_candidate_configuration_and_commit_must_match_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_split_manifest(self.train, self.validation, self.sealed)
            freeze_experiment(manifest, ["candidate-a"], {"budget": 100}, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", root / "freeze.json")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation, self.sealed,
                                   root / "bad-candidate.json", candidate_manifest=["candidate-b"],
                                   configuration={"budget": 100}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation, self.sealed,
                                   root / "bad-config.json", candidate_manifest=["candidate-a"],
                                   configuration={"budget": 101}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(root / "freeze.json", self.train, self.validation, self.sealed,
                                   root / "bad-commit.json", candidate_manifest=["candidate-a"],
                                   configuration={"budget": 100}, code_commit="different-commit")

    def test_sealed_partition_mutation_blocks_unseal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_split_manifest(self.train, self.validation, self.sealed)
            freeze_experiment(manifest, ["candidate-a"], {"budget": 100}, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                              root / "freeze.json")
            altered = [{"id": "se1", "x": 999}]
            with self.assertRaises(ExperimentProtocolError):
                unseal_sealed_test(
                    root / "freeze.json", self.train, self.validation, altered, root / "unseal.json",
                    candidate_manifest=["candidate-a"], configuration={"budget": 100}, code_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")


if __name__ == "__main__":
    unittest.main()
