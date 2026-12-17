import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.forgetting_monitor import build_forgetting_protocol
from adgi.native_fingerprints import build_base_fingerprint_manifest, canonical_sha256
from adgi.native_tokenizer_artifact import save_tokenizer_artifact, tokenizer_to_artifact_metadata
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import ADGINativeTransformer, ByteTokenizer, NativeTransformerConfig
from adgi.native_version_package import (
    MANIFEST_NAME,
    build_version_package,
    verify_version_package,
)


class NativeVersionPackageTests(unittest.TestCase):
    def make_package(self, root: Path, *, include_parent=False, tie_embeddings=False,
                     activation_checkpointing=False, reserved_token_ids=()):
        root.mkdir(parents=True, exist_ok=True)
        tokenizer = ByteTokenizer()
        tokenizer_result = save_tokenizer_artifact(tokenizer, root / "tokenizer.json")
        protocol = build_forgetting_protocol(
            "a" * 64,
            {
                "retained": {"role": "retained", "weight": 1.0, "minimum_score": 0.5},
                "new": {"role": "new", "weight": 1.0},
            },
            penalty_lambda=1.0,
        )
        config = NativeTransformerConfig(
            vocab_size=max(260, max(reserved_token_ids, default=259) + 1),
            d_model=16, n_layers=2, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=32,
            tie_embeddings=tie_embeddings,
            activation_checkpointing=activation_checkpointing,
            reserved_token_ids=tuple(reserved_token_ids),
        )
        model = ADGINativeTransformer(config)
        tokenizer_metadata = tokenizer_to_artifact_metadata(tokenizer)
        save_native_checkpoint(root / "model.pt", model, tokenizer_metadata=tokenizer_metadata)
        base_manifest = build_base_fingerprint_manifest(config, tokenizer, model)
        data_fingerprint = "c" * 64
        files = {
            "base_fingerprint_manifest": json.dumps(base_manifest, sort_keys=True).encode(),
            "source_manifest": json.dumps({
                "source": "approved",
                "training_data_fingerprint": data_fingerprint,
            }, sort_keys=True).encode(),
            "split_manifest": b'{"split":"frozen"}',
            "training_report": b'{"steps":1}',
            "evaluation_protocol": json.dumps(protocol, sort_keys=True).encode(),
            "evaluation_report": json.dumps({
                "protocol_sha256": protocol["protocol_sha256"],
                "decision": "REJECT_CANDIDATE",
            }, sort_keys=True).encode(),
        }
        if include_parent:
            files["parent_checkpoint"] = b"parent-checkpoint-bytes"
        paths = {
            "model_checkpoint": "model.pt",
            "tokenizer_artifact": "tokenizer.json",
            "base_fingerprint_manifest": "base_fingerprint.json",
            "source_manifest": "source.json",
            "split_manifest": "split.json",
            "training_report": "training.json",
            "evaluation_protocol": "evaluation_protocol.json",
            "evaluation_report": "evaluation.json",
        }
        if include_parent:
            paths["parent_checkpoint"] = "parent.pt"
        for name, content in files.items():
            if name == "tokenizer_artifact":
                continue
            (root / paths[name]).write_bytes(content)
        split_digest = hashlib.sha256((root / paths["split_manifest"]).read_bytes()).hexdigest()
        report_digest = hashlib.sha256((root / paths["evaluation_report"]).read_bytes()).hexdigest()
        metadata = {
            "run_id": "run-0001",
            "code_commit": "b" * 40,
            "python_version": "3.12.0",
            "torch_version": "2.6.0",
            "seed": 17,
            "base_fingerprint": base_manifest["base_fingerprint"],
            "tokenizer_fingerprint": base_manifest["tokenizer_fingerprint"],
            "tokenizer_artifact_sha256": tokenizer_result["tokenizer_sha256"],
            "training_data_fingerprint": data_fingerprint,
            "split_manifest_sha256": split_digest,
            "optimizer_policy": "FRESH",
            "training_config": {"epochs": 1, "learning_rate": 0.001},
            "evaluation_protocol_sha256": protocol["protocol_sha256"],
            "evaluation_report_sha256": report_digest,
        }
        if include_parent:
            metadata["parent_checkpoint_sha256"] = hashlib.sha256(files["parent_checkpoint"]).hexdigest()
        return metadata, paths


    def test_activation_checkpointing_is_not_part_of_packaged_base_architecture_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default_root = root / "default-policy"
            enabled_root = root / "checkpointing-enabled"
            default_metadata, default_paths = self.make_package(default_root)
            enabled_metadata, enabled_paths = self.make_package(
                enabled_root, activation_checkpointing=True,
            )
            self.assertEqual(
                default_metadata["base_fingerprint"],
                enabled_metadata["base_fingerprint"],
            )
            self.assertEqual(
                default_metadata["tokenizer_fingerprint"],
                enabled_metadata["tokenizer_fingerprint"],
            )
            for package_root, metadata, paths in (
                (default_root, default_metadata, default_paths),
                (enabled_root, enabled_metadata, enabled_paths),
            ):
                architecture = json.loads(
                    (package_root / paths["base_fingerprint_manifest"]).read_text()
                )["architecture"]["config"]
                self.assertNotIn("activation_checkpointing", architecture)
                build_version_package(package_root, metadata=metadata, artifacts=paths)

    def test_reserved_token_ids_are_bound_in_packaged_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "reserved-row"
            metadata, paths = self.make_package(root, reserved_token_ids=(260,))
            manifest = json.loads(
                (root / paths["base_fingerprint_manifest"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["architecture"]["config"]["reserved_token_ids"], [260],
            )
            built = build_version_package(root, metadata=metadata, artifacts=paths)
            verified = verify_version_package(
                root, expected_package_sha256=built["package_sha256"],
            )
            self.assertEqual(verified["schema"], "adgi-training-version-package-v1")

    def test_checkpoint_architecture_and_tokenizer_must_match_base_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "architecture-mismatch"
            metadata, paths = self.make_package(root)
            wrong_config = NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=2, n_heads=2,
                n_kv_heads=1, d_ff=64, max_seq_len=32,
            )
            wrong_model = ADGINativeTransformer(wrong_config)
            save_native_checkpoint(
                root / paths["model_checkpoint"],
                wrong_model,
                tokenizer_metadata=tokenizer_to_artifact_metadata(ByteTokenizer()),
            )
            with self.assertRaisesRegex(ValueError, "architecture does not match"):
                build_version_package(root, metadata=metadata, artifacts=paths)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tokenizer-mismatch"
            metadata, paths = self.make_package(root)
            # Keep architecture identical to make_package(); this case isolates
            # tokenizer identity instead of failing earlier on architecture.
            model = ADGINativeTransformer(NativeTransformerConfig(
                vocab_size=260, d_model=16, n_layers=2, n_heads=2,
                n_kv_heads=1, d_ff=32, max_seq_len=32,
                tie_embeddings=False,
            ))
            save_native_checkpoint(
                root / paths["model_checkpoint"],
                model,
                tokenizer_metadata={"tokenizer": "forged-tokenizer", "vocab_size": 260},
            )
            with self.assertRaisesRegex(ValueError, "tokenizer does not match"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_checkpoint_rejects_state_entries_outside_base_parameter_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "extra-state"
            metadata, paths = self.make_package(root)
            checkpoint_path = root / paths["model_checkpoint"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            checkpoint["model_state"]["rogue.weight"] = torch.zeros(1)
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "outside the base fingerprint parameter schema"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_tied_embedding_checkpoint_accepts_shared_storage_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "valid-tied-alias"
            metadata, paths = self.make_package(root, tie_embeddings=True)
            built = build_version_package(root, metadata=metadata, artifacts=paths)
            verified = verify_version_package(
                root, expected_package_sha256=built["package_sha256"],
            )
            self.assertEqual(verified["schema"], "adgi-training-version-package-v1")

    def test_tied_embedding_checkpoint_requires_lm_head_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "missing-tied-alias"
            metadata, paths = self.make_package(root, tie_embeddings=True)
            checkpoint_path = root / paths["model_checkpoint"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            checkpoint["model_state"].pop("lm_head.weight", None)
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "missing the lm_head.weight state alias"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_tied_embedding_alias_rejects_wrong_view_even_when_storage_is_shared(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "wrong-tied-view"
            metadata, paths = self.make_package(root, tie_embeddings=True)
            checkpoint_path = root / paths["model_checkpoint"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            checkpoint["model_state"]["lm_head.weight"] = (
                checkpoint["model_state"]["lm_head.weight"].view(-1)
            )
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "outside the base fingerprint parameter schema"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_tied_embedding_alias_must_share_storage_not_only_equal_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "copied-tied-alias"
            metadata, paths = self.make_package(root, tie_embeddings=True)
            checkpoint_path = root / paths["model_checkpoint"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            checkpoint["model_state"]["lm_head.weight"] = (
                checkpoint["model_state"]["lm_head.weight"].clone()
            )
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "outside the base fingerprint parameter schema"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_base_fingerprint_payload_digests_are_recomputed_and_bound_to_tokenizer_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "forged-architecture"
            metadata, paths = self.make_package(root)
            base_path = root / paths["base_fingerprint_manifest"]
            base = json.loads(base_path.read_text(encoding="utf-8"))
            base["architecture"]["config"]["d_model"] = 32
            base_path.write_text(json.dumps(base, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "architecture digest does not match"):
                build_version_package(root, metadata=metadata, artifacts=paths)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "forged-tokenizer"
            metadata, paths = self.make_package(root)
            base_path = root / paths["base_fingerprint_manifest"]
            base = json.loads(base_path.read_text(encoding="utf-8"))
            base["tokenizer"]["vocab_size"] = 999
            base_path.write_text(json.dumps(base, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tokenizer digest does not match"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_build_verify_and_detect_artifact_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            built = build_version_package(root, metadata=metadata, artifacts=paths)
            verified = verify_version_package(
                root, expected_package_sha256=built["package_sha256"],
            )
            self.assertEqual(verified["schema"], "adgi-training-version-package-v1")
            self.assertEqual(built["artifact_count"], 8)
            (root / paths["model_checkpoint"]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "integrity mismatch: model_checkpoint"):
                verify_version_package(root)

    def test_manifest_is_immutable_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            build_version_package(root, metadata=metadata, artifacts=paths)
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                build_version_package(root, metadata=metadata, artifacts=paths)
            self.assertTrue((root / MANIFEST_NAME).is_file())

    def test_parent_checkpoint_digest_must_match_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root, include_parent=True)
            metadata["parent_checkpoint_sha256"] = "d" * 64
            with self.assertRaisesRegex(ValueError, "parent checkpoint artifact digest"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_unsafe_and_duplicate_artifact_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            unsafe = dict(paths)
            unsafe["source_manifest"] = "../outside.json"
            with self.assertRaisesRegex(ValueError, "unsafe .*artifact path"):
                build_version_package(root, metadata=metadata, artifacts=unsafe)
            duplicate = dict(paths)
            duplicate["source_manifest"] = duplicate["training_report"]
            with self.assertRaisesRegex(ValueError, "assigned more than once"):
                build_version_package(root, metadata=metadata, artifacts=duplicate)

    def test_evaluation_report_must_reference_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            (root / paths["evaluation_report"]).write_text(
                json.dumps({"protocol_sha256": "d" * 64}), encoding="utf-8",
            )
            metadata["evaluation_report_sha256"] = hashlib.sha256(
                (root / paths["evaluation_report"]).read_bytes()
            ).hexdigest()
            with self.assertRaisesRegex(ValueError, "does not reference"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_self_reported_but_malformed_evaluation_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            protocol_path = root / paths["evaluation_protocol"]
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            protocol["unreviewed_policy"] = True
            protocol_path.write_text(json.dumps(protocol, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fields do not match"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_tokenizer_internal_digest_and_schema_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            tokenizer_path = root / paths["tokenizer_artifact"]
            artifact = json.loads(tokenizer_path.read_text(encoding="utf-8"))
            artifact["tokenizer_metadata"]["vocab_size"] = 999
            tokenizer_path.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tokenizer artifact SHA-256 mismatch"):
                build_version_package(root, metadata=metadata, artifacts=paths)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            tokenizer_path = root / paths["tokenizer_artifact"]
            artifact = json.loads(tokenizer_path.read_text(encoding="utf-8"))
            artifact["schema"] = "unknown-tokenizer-schema"
            tokenizer_path.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported tokenizer artifact schema"):
                build_version_package(root, metadata=metadata, artifacts=paths)

    def test_verify_revalidates_protocol_and_tokenizer_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "protocol-package"
            metadata, paths = self.make_package(root)
            build_version_package(root, metadata=metadata, artifacts=paths)
            protocol_path = root / paths["evaluation_protocol"]
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            protocol["unreviewed_policy"] = True
            protocol_path.write_text(json.dumps(protocol, sort_keys=True), encoding="utf-8")
            manifest_path = root / MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            protocol_entry = manifest["artifacts"]["evaluation_protocol"]
            protocol_bytes = protocol_path.read_bytes()
            protocol_entry["sha256"] = hashlib.sha256(protocol_bytes).hexdigest()
            protocol_entry["size_bytes"] = len(protocol_bytes)
            manifest.pop("package_sha256")
            manifest["package_sha256"] = canonical_sha256(manifest)
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fields do not match"):
                verify_version_package(root)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tokenizer-package"
            metadata, paths = self.make_package(root)
            build_version_package(root, metadata=metadata, artifacts=paths)
            tokenizer_path = root / paths["tokenizer_artifact"]
            tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
            tokenizer["tokenizer_metadata"]["vocab_size"] = 999
            tokenizer_path.write_text(json.dumps(tokenizer, sort_keys=True), encoding="utf-8")
            manifest_path = root / MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            tokenizer_entry = manifest["artifacts"]["tokenizer_artifact"]
            tokenizer_bytes = tokenizer_path.read_bytes()
            tokenizer_entry["sha256"] = hashlib.sha256(tokenizer_bytes).hexdigest()
            tokenizer_entry["size_bytes"] = len(tokenizer_bytes)
            manifest.pop("package_sha256")
            manifest["package_sha256"] = canonical_sha256(manifest)
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tokenizer artifact SHA-256 mismatch"):
                verify_version_package(root)

    def test_symlink_artifact_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            outside = Path(directory) / "outside.json"
            outside.write_text('{"training_data_fingerprint":"' + ("c" * 64) + '"}', encoding="utf-8")
            link = root / "source-link.json"
            os.symlink(outside, link)
            paths["source_manifest"] = "source-link.json"
            with self.assertRaisesRegex(ValueError, "unsafe or unavailable"):
                build_version_package(root, metadata=metadata, artifacts=paths)


    def test_fifo_artifact_is_rejected_without_blocking(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable on this platform")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            fifo = root / "source-manifest.fifo"
            os.mkfifo(fifo)
            paths["source_manifest"] = fifo.name
            with self.assertRaisesRegex(ValueError, "regular file"):
                build_version_package(root, metadata=metadata, artifacts=paths)


    def test_unknown_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            metadata["unreviewed_flag"] = True
            with self.assertRaisesRegex(ValueError, "unsupported fields"):
                build_version_package(root, metadata=metadata, artifacts=paths)


    def test_verify_rejects_rehashed_malformed_evaluation_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            build_version_package(root, metadata=metadata, artifacts=paths)
            protocol_path = root / paths["evaluation_protocol"]
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            protocol["unreviewed_policy"] = True
            protocol_path.write_text(json.dumps(protocol, sort_keys=True), encoding="utf-8")
            manifest_path = root / MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw = protocol_path.read_bytes()
            manifest["artifacts"]["evaluation_protocol"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest["artifacts"]["evaluation_protocol"]["size_bytes"] = len(raw)
            payload = dict(manifest)
            payload.pop("package_sha256")
            manifest["package_sha256"] = canonical_sha256(payload)
            manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fields do not match"):
                verify_version_package(root)

    def test_verify_rejects_rehashed_tokenizer_with_forged_internal_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "package"
            metadata, paths = self.make_package(root)
            build_version_package(root, metadata=metadata, artifacts=paths)
            tokenizer_path = root / paths["tokenizer_artifact"]
            tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
            tokenizer["tokenizer_metadata"]["vocab_size"] = 999
            tokenizer_path.write_text(json.dumps(tokenizer, sort_keys=True), encoding="utf-8")
            manifest_path = root / MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw = tokenizer_path.read_bytes()
            manifest["artifacts"]["tokenizer_artifact"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest["artifacts"]["tokenizer_artifact"]["size_bytes"] = len(raw)
            payload = dict(manifest)
            payload.pop("package_sha256")
            manifest["package_sha256"] = canonical_sha256(payload)
            manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tokenizer artifact SHA-256 mismatch"):
                verify_version_package(root)


if __name__ == "__main__":
    unittest.main()
