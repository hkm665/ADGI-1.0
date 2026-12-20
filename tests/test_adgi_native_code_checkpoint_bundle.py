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


def migration_manifest(checkpoint=None):
    value = {
        "schema": MIGRATION_SCHEMA,
        "parent_release_id": "parent-v1",
        "parent_codebook_digest": "a" * 64,
        "child_release_id": "child-v2",
        "source_checkpoint_sha256": "c" * 64,
        "source_model_state_sha256": "d" * 64,
        "source_optimizer_state_sha256": "f" * 64,
        "model_migration": {"copied": 4},
        "optimizer_migration": {"migrated_parameters": 4},
        "optimizer_state_migrated": True,
    }
    if checkpoint is not None:
        # Keep the fixture bound to the production digest contract. A copied
        # implementation can silently drift in canonicalization details.
        from adgi.native_code_checkpoint_bundle import _checkpoint_model_digest
        value["destination_model_state_sha256"] = _checkpoint_model_digest(
            checkpoint["model_state"]
        )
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
        checkpoint = checkpoint if checkpoint is not None else self.checkpoint()
        return publish_checkpoint_bundle(
            checkpoint,
            migration_manifest(checkpoint),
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


    def test_end_to_end_migration_dry_run_and_publish_preserve_best_checkpoint(self):
        import copy
        from adgi.codebook_registry import (
            checkpoint_release_binding,
            create_root_release,
            extend_release,
        )
        from adgi.native_code_checkpoint_migration import migrate_native_checkpoint_file
        from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit
        from adgi.native_code_transformer import ADGINativeCodeLanguageModel

        parent_codes = [DICTIONARY_CODE_BASE + 11, DICTIONARY_CODE_BASE + 12]
        parent = create_root_release("bundle-parent-v1", FixedWidthNaturalLanguageCodec([
            InformationUnit("甲", parent_codes[0], "word", "zh"),
            InformationUnit("乙", parent_codes[1], "word", "zh"),
        ], version="v1"))
        child = extend_release(parent, release_id="bundle-child-v2", version="v2", additions=[
            InformationUnit("甲乙", DICTIONARY_CODE_BASE + 13, "phrase", "zh"),
        ])
        config = dict(d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                      dropout=0.0, max_sequence_length=8, causal=True)
        model = ADGINativeCodeLanguageModel(parent_codes, **config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        inputs = torch.tensor([[1, parent_codes[0], parent_codes[1]]], dtype=torch.long)
        targets = torch.tensor([[parent_codes[0], parent_codes[1], 2]], dtype=torch.long)
        model(inputs, targets)["loss"].backward()
        optimizer.step()
        best_model = copy.deepcopy(model)
        checkpoint = {
            "schema": "adgi-native-code-lm-checkpoint-v1",
            "epoch": 1,
            "best_validation_nll": 1.0,
            "stale_epochs": 0,
            "model_config": config,
            "training_config": {"epochs": 4, "learning_rate": 1e-3},
            "scheduler_state": {"last_epoch": 1},
            "codebook_metadata": parent.codec.to_metadata(),
            "codebook_sha256": parent.digest,
            "codebook_release_binding": checkpoint_release_binding(parent.codec, parent.to_manifest()),
            "corpus_sha256": "a" * 64,
            "model_state": copy.deepcopy(model.state_dict()),
            "optimizer_state": copy.deepcopy(optimizer.state_dict()),
            "history": [{"epoch": 1, "validation_nll_per_code": 1.0}],
            "best_checkpoint": {
                "schema": "adgi-native-code-lm-best-v1",
                "model_config": config,
                "codebook_metadata": parent.codec.to_metadata(),
                "codebook_sha256": parent.digest,
                "codebook_release_binding": checkpoint_release_binding(parent.codec, parent.to_manifest()),
                "corpus_sha256": "a" * 64,
                "model_state": copy.deepcopy(best_model.state_dict()),
                "best_epoch": 1,
                "best_validation": {"nll_per_code": 1.0},
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pt"
            torch.save(checkpoint, source)
            original_digest = hashlib.sha256(source.read_bytes()).hexdigest()
            destination = Path(temporary) / "published"
            dry = migrate_native_checkpoint_file(
                source, parent, child, model, optimizer, destination, dry_run=True,
                generation_id="dry-generation",
            )
            self.assertEqual(dry["status"], "dry_run_validated")
            self.assertFalse(dry["files_written"])
            self.assertFalse(destination.exists())
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_digest)

            ambiguous_best = Path(temporary) / "ambiguous-best.pt"
            torch.save(checkpoint["best_checkpoint"], ambiguous_best)
            with self.assertRaisesRegex(ValueError, "must not be supplied"):
                migrate_native_checkpoint_file(
                    source, parent, child, model, optimizer,
                    Path(temporary) / "ambiguous-destination",
                    source_best_checkpoint_path=ambiguous_best,
                )
            self.assertFalse((Path(temporary) / "ambiguous-destination").exists())

            invalid_history = copy.deepcopy(checkpoint)
            invalid_history["history"][0]["validation_nll_per_code"] = float("nan")
            invalid_history_path = Path(temporary) / "nan-history.pt"
            torch.save(invalid_history, invalid_history_path)
            with self.assertRaisesRegex(ValueError, "invalid validation metric"):
                migrate_native_checkpoint_file(
                    invalid_history_path, parent, child, model, optimizer,
                    Path(temporary) / "nan-history-destination",
                )

            published = migrate_native_checkpoint_file(
                source, parent, child, model, optimizer, destination,
                generation_id="migrated-generation",
            )
            self.assertEqual(published["status"], "published")
            migrated = verify_checkpoint_bundle(destination)["checkpoint"]
            self.assertEqual(migrated["codebook_sha256"], child.digest)
            self.assertEqual(migrated["best_checkpoint"]["codebook_sha256"], child.digest)
            self.assertEqual(migrated["best_checkpoint"]["best_epoch"], 1)
            self.assertEqual(migrated["training_config"], checkpoint["training_config"])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_digest)
            self.assertEqual(
                migrated["model_state"]["objective.active_dictionary_mask"].tolist(),
                [True, True, False],
            )

            # Re-hashing the checkpoint file must not make inconsistent best
            # metadata acceptable: the bundle verifier cross-checks it against
            # the last-checkpoint history and training identity.
            from adgi.native_code_checkpoint_bundle import publish_checkpoint_bundle
            manifest_path = destination / "generations" / "migrated-generation" / "migration-manifest.json"
            migration_manifest_value = json.loads(manifest_path.read_text())
            for suffix, mutate, message in (
                ("best-corpus", lambda payload: payload["best_checkpoint"].__setitem__("corpus_sha256", "0" * 64), "best checkpoint training identity"),
                ("best-metric", lambda payload: payload["best_checkpoint"]["best_validation"].__setitem__("nll_per_code", 1.25), "best checkpoint epoch or metric"),
            ):
                tampered = copy.deepcopy(migrated)
                mutate(tampered)
                tampered_root = Path(temporary) / suffix
                publish_checkpoint_bundle(
                    tampered, migration_manifest_value, tampered_root,
                    generation_id=f"{suffix}-generation",
                )
                with self.assertRaisesRegex(ValueError, message):
                    verify_checkpoint_bundle(tampered_root)

            # Legacy layout: last.pt omits the embedded best snapshot and
            # stores the independently authenticated best.pt beside it.
            legacy_checkpoint = copy.deepcopy(checkpoint)
            external_best = legacy_checkpoint.pop("best_checkpoint")
            legacy_source = Path(temporary) / "legacy-last.pt"
            legacy_best = Path(temporary) / "legacy-best.pt"
            torch.save(legacy_checkpoint, legacy_source)
            torch.save(external_best, legacy_best)
            legacy_digest = hashlib.sha256(legacy_source.read_bytes()).hexdigest()
            legacy_destination = Path(temporary) / "legacy-published"
            legacy_result = migrate_native_checkpoint_file(
                legacy_source, parent, child, model, optimizer, legacy_destination,
                source_best_checkpoint_path=legacy_best,
                generation_id="legacy-migrated-generation",
            )
            self.assertEqual(legacy_result["status"], "published")
            legacy_migrated = verify_checkpoint_bundle(legacy_destination)["checkpoint"]
            self.assertEqual(legacy_migrated["best_checkpoint"]["codebook_sha256"], child.digest)
            self.assertEqual(legacy_migrated["best_checkpoint"]["best_epoch"], 1)
            self.assertEqual(
                hashlib.sha256(legacy_source.read_bytes()).hexdigest(), legacy_digest,
            )

            # A checkpoint envelope must have a contiguous, complete epoch history.
            for suffix, mutate_last in (
                ("wrong-history-epoch", lambda item: item["history"][0].update(epoch=2)),
                ("wrong-last-epoch", lambda item: item.update(epoch=2)),
            ):
                bad_last = copy.deepcopy(legacy_checkpoint)
                mutate_last(bad_last)
                bad_last_path = Path(temporary) / f"{suffix}.pt"
                torch.save(bad_last, bad_last_path)
                bad_destination = Path(temporary) / suffix
                with self.assertRaises(ValueError):
                    migrate_native_checkpoint_file(
                        bad_last_path, parent, child, model, optimizer, bad_destination,
                        source_best_checkpoint_path=legacy_best,
                        generation_id=f"{suffix}-generation",
                    )
                self.assertFalse(bad_destination.exists())

            same_path_destination = Path(temporary) / "same-path-destination"
            with self.assertRaisesRegex(ValueError, "must differ"):
                migrate_native_checkpoint_file(
                    legacy_source, parent, child, model, optimizer,
                    same_path_destination,
                    source_best_checkpoint_path=legacy_source,
                )
            self.assertFalse(same_path_destination.exists())

            # External best snapshots with mismatched training identity or
            # selection metadata must fail before publishing any generation.
            for suffix, mutate_best in (
                ("wrong-epoch", lambda item: item.update(best_epoch=2)),
                ("wrong-corpus", lambda item: item.update(corpus_sha256="b" * 64)),
                ("wrong-metric", lambda item: item.update(best_validation={"nll_per_code": 2.0})),
            ):
                bad_best = copy.deepcopy(external_best)
                mutate_best(bad_best)
                bad_best_path = Path(temporary) / f"{suffix}.pt"
                torch.save(bad_best, bad_best_path)
                bad_destination = Path(temporary) / suffix
                with self.assertRaises(ValueError):
                    migrate_native_checkpoint_file(
                        legacy_source, parent, child, model, optimizer, bad_destination,
                        source_best_checkpoint_path=bad_best_path,
                        generation_id=f"{suffix}-generation",
                    )
                self.assertFalse(bad_destination.exists())


    def test_path_traversal_generation_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "generation_id"):
                self.publish(temporary, generation_id="..")
            self.assertFalse((Path(temporary) / "CURRENT").exists())


    def _rewrite_checkpoint_and_bundle_file_hash(self, root, mutate):
        directory = Path(root) / "generations" / "generation-1"
        checkpoint_path = directory / "checkpoint.pt"
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        mutate(payload)
        torch.save(payload, checkpoint_path)
        bundle_path = directory / "bundle-manifest.json"
        bundle = json.loads(bundle_path.read_text())
        data = checkpoint_path.read_bytes()
        bundle["files"]["checkpoint.pt"] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
        bundle_path.write_text(json.dumps(bundle, sort_keys=True, separators=(",", ":")) + "\n")

    def test_model_state_digest_rejects_rehashed_checkpoint_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-1")
            def mutate(payload):
                payload["model_state"]["weight"][0] += 1
            self._rewrite_checkpoint_and_bundle_file_hash(temporary, mutate)
            with self.assertRaisesRegex(ValueError, "model-state digest"):
                verify_checkpoint_bundle(temporary)

    def test_bundle_verifier_rejects_optimizer_state_for_unknown_parameter(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.publish(temporary, generation_id="generation-unknown-optimizer-state")
            directory = Path(temporary) / "generations" / "generation-unknown-optimizer-state"
            checkpoint_path = directory / "checkpoint.pt"
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            payload["optimizer_state"]["state"][999999] = {
                "step": torch.tensor(1),
                "exp_avg": torch.zeros(1),
                "exp_avg_sq": torch.zeros(1),
            }
            torch.save(payload, checkpoint_path)
            bundle_path = directory / "bundle-manifest.json"
            bundle = json.loads(bundle_path.read_text())
            data = checkpoint_path.read_bytes()
            bundle["files"]["checkpoint.pt"] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
            bundle_path.write_text(json.dumps(bundle, sort_keys=True, separators=(",", ":")) + "\n")
            with self.assertRaisesRegex(ValueError, "unknown parameter ID"):
                verify_checkpoint_bundle(temporary)

    def test_optimizer_digest_rejects_string_alias_and_invalid_parameter_ids(self):
        from adgi.native_code_checkpoint_bundle import _checkpoint_optimizer_digest

        base = {
            "state": {0: {"step": torch.tensor(1)}},
            "param_groups": [{"params": [0]}],
        }
        with self.assertRaisesRegex(ValueError, "unknown or invalid parameter ID"):
            aliased = copy.deepcopy(base)
            aliased["state"]["0"] = {"step": torch.tensor(9)}
            _checkpoint_optimizer_digest(aliased, [["encoder.weight"]])
        for bad_id in (True, "0", -1):
            with self.subTest(parameter_id=bad_id):
                malformed = {
                    "state": {},
                    "param_groups": [{"params": [bad_id]}],
                }
                with self.assertRaisesRegex(ValueError, "parameter ID is invalid"):
                    _checkpoint_optimizer_digest(malformed, [["encoder.weight"]])

    def test_optimizer_state_digest_rejects_rehashed_checkpoint_tampering(self):
        from adgi.native_code_checkpoint_bundle import _checkpoint_optimizer_digest

        state = {
            "state": {0: {"step": torch.tensor(1), "exp_avg": torch.tensor([1.0, 2.0])}},
            "param_groups": [{"params": [0], "lr": 0.001}],
        }
        groups = [["encoder.weight"]]
        expected = _checkpoint_optimizer_digest(state, groups)
        state["state"][0]["exp_avg"][0] += 1
        self.assertNotEqual(expected, _checkpoint_optimizer_digest(state, groups))
        unknown = {
            "state": {0: {"step": torch.tensor(1)}, 999999: {"step": torch.tensor(2)}},
            "param_groups": [{"params": [0]}],
        }
        with self.assertRaisesRegex(ValueError, "unknown or invalid parameter ID"):
            _checkpoint_optimizer_digest(unknown, [["encoder.weight"]])


if __name__ == "__main__":
    unittest.main()
