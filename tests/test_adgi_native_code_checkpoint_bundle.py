from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_code_checkpoint_bundle import (
    BUNDLE_SCHEMA,
    MIGRATION_SCHEMA,
    publish_checkpoint_bundle,
    rollback_checkpoint_bundle,
    verify_checkpoint_bundle,
)


def migration_manifest():
    value = {
        "schema": MIGRATION_SCHEMA,
        "parent_release_id": "parent-v1",
        "parent_codebook_digest": "a" * 64,
        "child_release_id": "child-v2",
        "child_codebook_digest": "b" * 64,
        "source_checkpoint_sha256": "c" * 64,
        "source_model_state_sha256": "d" * 64,
        "destination_model_state_sha256": "e" * 64,
        "source_optimizer_state_sha256": "f" * 64,
        "destination_optimizer_state_sha256": "0" * 64,
        "model_migration": {"copied": 4},
        "optimizer_migration": {"migrated_parameters": 4},
        "optimizer_state_migrated": True,
    }
    value["manifest_payload_sha256"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return value


class NativeCheckpointBundleTests(unittest.TestCase):
    def checkpoint(self, marker=1):
        return {
            "schema": "adgi-native-code-lm-checkpoint-v1",
            "epoch": 7,
            "model_state": {"weight": torch.tensor([float(marker), 2.0])},
            "optimizer_state": {"state": {0: {"step": torch.tensor(3)}}},
            "scheduler_state": {"last_epoch": 7},
            "history": [{"epoch": 7}],
            "torch_rng_state": torch.get_rng_state().clone(),
            "training_config": {"seed": 20261220},
            "corpus_sha256": "1" * 64,
        }

    def publish(self, root, checkpoint=None, expected_current=None, generation_id=None):
        return publish_checkpoint_bundle(
            checkpoint or self.checkpoint(),
            migration_manifest(),
            root,
            expected_current=expected_current,
            generation_id=generation_id,
        )

    def test_publish_round_trips_complete_checkpoint_envelope(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = self.checkpoint()
            source_snapshot = dict(source)
            result = self.publish(temporary, source, generation_id="generation-1")
            self.assertEqual(result["status"], "published")
            verified = verify_checkpoint_bundle(temporary)
            self.assertEqual(verified["generation_id"], "generation-1")
            restored = verified["checkpoint"]
            for key in ("epoch", "scheduler_state", "history", "training_config", "corpus_sha256"):
                self.assertEqual(restored[key], source_snapshot[key])
            self.assertTrue(torch.equal(restored["model_state"]["weight"], source["model_state"]["weight"]))
            self.assertEqual(source["epoch"], 7)
            self.assertFalse((Path(temporary) / "generations" / "generation-1" / "checkpoint.pt").is_symlink())

    def test_compare_and_swap_rejects_stale_writer_without_changing_current(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            with self.assertRaisesRegex(RuntimeError, "compare-and-swap"):
                self.publish(temporary, expected_current=None, generation_id="generation-2")
            self.assertEqual(verify_checkpoint_bundle(temporary)["generation_id"], "generation-1")
            self.assertFalse((Path(temporary) / "generations" / "generation-2").exists())

    def test_second_generation_and_rollback_preserve_both_immutable_generations(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            self.publish(temporary, self.checkpoint(marker=9), expected_current="generation-1", generation_id="generation-2")
            self.assertEqual(verify_checkpoint_bundle(temporary)["generation_id"], "generation-2")
            result = rollback_checkpoint_bundle(
                temporary, "generation-1", expected_current="generation-2",
            )
            self.assertEqual(result["status"], "rolled_back")
            self.assertEqual(verify_checkpoint_bundle(temporary)["generation_id"], "generation-1")
            old = verify_checkpoint_bundle(temporary, "generation-2")["checkpoint"]
            self.assertEqual(old["model_state"]["weight"][0].item(), 9.0)

    def test_checkpoint_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            path = Path(temporary) / "generations" / "generation-1" / "checkpoint.pt"
            path.write_bytes(path.read_bytes() + b"tamper")
            with self.assertRaisesRegex(ValueError, "integrity"):
                verify_checkpoint_bundle(temporary)

    def test_migration_manifest_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            path = Path(temporary) / "generations" / "generation-1" / "migration-manifest.json"
            value = json.loads(path.read_text())
            value["child_release_id"] = "forged"
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "integrity"):
                verify_checkpoint_bundle(temporary)

    def test_invalid_migration_digest_fails_before_creating_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = migration_manifest()
            manifest["child_release_id"] = "tampered"
            with self.assertRaisesRegex(ValueError, "digest"):
                publish_checkpoint_bundle(self.checkpoint(), manifest, temporary)
            self.assertFalse((Path(temporary) / "CURRENT").exists())
            self.assertFalse((Path(temporary) / "generations" / "generation-1").exists())

    def test_invalid_rollback_target_leaves_current_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            with self.assertRaises(FileNotFoundError):
                rollback_checkpoint_bundle(
                    temporary, "missing-generation", expected_current="generation-1",
                )
            self.assertEqual(verify_checkpoint_bundle(temporary)["generation_id"], "generation-1")

    def test_concurrent_writer_lock_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / ".migration.lock").write_text("held")
            with self.assertRaisesRegex(RuntimeError, "holds the lock"):
                self.publish(temporary, generation_id="generation-1")
            self.assertFalse((Path(temporary) / "CURRENT").exists())

    def test_pointer_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            (Path(temporary) / "CURRENT").write_text("../generation-1\n")
            with self.assertRaisesRegex(ValueError, "invalid generation"):
                verify_checkpoint_bundle(temporary)


if __name__ == "__main__":
    unittest.main()
