"""Fail-closed provenance gates for Native semantic SFT."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_sft_data import validate_semantic_sft_authorization


class NativeSFTAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "train.jsonl"
        self.data.write_text('{"id":"a"}\n', encoding="utf-8")
        self.digest = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.manifest = self.root / "manifest.json"

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self, value):
        self.manifest.write_text(json.dumps(value), encoding="utf-8")

    def test_synthetic_smoke_requires_explicit_opt_in_and_is_never_deployment_eligible(self):
        value = {
            "schema_version": "adgi-native-semantic-sft-corpus-v2",
            "label_provenance": "synthetic_templates_not_human_annotated",
            "purpose": "pipeline and bounded semantic-frame task smoke data only",
            "files": {"train.jsonl": {"sha256": self.digest}},
        }
        self.write_manifest(value)
        with self.assertRaisesRegex(ValueError, "choose exactly one authorization mode"):
            validate_semantic_sft_authorization(self.data, data_sha256=self.digest, manifest_path=self.manifest)
        result = validate_semantic_sft_authorization(
            self.data, data_sha256=self.digest, manifest_path=self.manifest,
            allow_synthetic_smoke=True,
        )
        self.assertEqual(result["mode"], "synthetic_smoke_only")
        self.assertFalse(result["training_authorized_for_capability_claim"])
        self.assertFalse(result["deployment_eligible"])

    def test_rejects_manifest_digest_mismatch(self):
        self.write_manifest({
            "schema_version": "adgi-native-semantic-sft-corpus-v2",
            "label_provenance": "synthetic_templates_not_human_annotated",
            "purpose": "pipeline and bounded semantic-frame task smoke data only",
            "files": {"train.jsonl": {"sha256": "0" * 64}},
        })
        with self.assertRaisesRegex(ValueError, "digest does not match"):
            validate_semantic_sft_authorization(
                self.data, data_sha256=self.digest, manifest_path=self.manifest,
                allow_synthetic_smoke=True,
            )

    def test_reviewed_training_requires_all_independent_provenance_gates(self):
        value = {
            "schema_version": "adgi-semantic-sft-authorization-v1",
            "files": {"train.jsonl": {"sha256": self.digest}},
            "authorization_status": "approved_for_training",
            "label_provenance": "human_adjudicated",
            "annotator_count": 2,
            "dataset_version": "v1",
            "training_scope": "Chinese semantic frames",
            "source_records": [{"source_ref": "corpus://source", "license_ref": "license://approved", "license_status": "approved"}],
            "expert_review": {"status": "passed", "review_ref": "review://expert"},
            "independent_verification": {"status": "passed", "review_ref": "review://independent"},
            "authorization_ref": "approval://training",
        }
        self.write_manifest(value)
        result = validate_semantic_sft_authorization(
            self.data, data_sha256=self.digest, manifest_path=self.manifest,
            authorize_reviewed_data=True,
        )
        self.assertEqual(result["mode"], "reviewed_training")
        self.assertTrue(result["training_authorized_for_capability_claim"])
        self.assertFalse(result["deployment_eligible"])

        value["independent_verification"]["status"] = "pending"
        self.write_manifest(value)
        with self.assertRaisesRegex(ValueError, "independent_verification"):
            validate_semantic_sft_authorization(
                self.data, data_sha256=self.digest, manifest_path=self.manifest,
                authorize_reviewed_data=True,
            )

    def test_reviewed_mode_rejects_synthetic_label_provenance(self):
        value = {
            "schema_version": "adgi-semantic-sft-authorization-v1",
            "files": {"train.jsonl": {"sha256": self.digest}},
            "authorization_status": "approved_for_training",
            "label_provenance": "synthetic_templates_not_human_annotated",
        }
        self.write_manifest(value)
        with self.assertRaisesRegex(ValueError, "human_adjudicated"):
            validate_semantic_sft_authorization(
                self.data, data_sha256=self.digest, manifest_path=self.manifest,
                authorize_reviewed_data=True,
            )


if __name__ == "__main__":
    unittest.main()
