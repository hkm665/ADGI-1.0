"""Tests for content-addressed version registration and atomic promotion."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_native_version_package import NativeVersionPackageTests
from adgi.native_version_package import build_version_package
import adgi.native_version_registry as registry_module
from adgi.native_version_registry import (
    abort_pending_promotion,
    get_active_version,
    promote_version,
    register_version_package,
    rollback_version,
    verify_version_registry,
    _append_event,
    _write_pointer,
)


class NativeVersionRegistryTests(unittest.TestCase):
    def make_registered(self, source_root: Path, registry_root: Path, suffix: str):
        fixture = NativeVersionPackageTests()
        metadata, paths = fixture.make_package(source_root)
        metadata["run_id"] = "run-" + suffix
        (source_root / paths["training_report"]).write_text(
            '{"run":"' + suffix + '"}', encoding="utf-8",
        )
        result = build_version_package(source_root, metadata=metadata, artifacts=paths)
        registered = register_version_package(registry_root, source_root)
        self.assertEqual(registered["package_sha256"], result["package_sha256"])
        return result["package_sha256"], source_root, registered["package_path"]

    def test_registration_fsyncs_package_tree_before_publish_and_parent_after_rename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            registry = root / "registry"
            fixture = NativeVersionPackageTests()
            metadata, paths = fixture.make_package(source)
            build_version_package(source, metadata=metadata, artifacts=paths)

            events = []
            original_tree = registry_module._fsync_tree
            original_directory = registry_module._fsync_directory
            original_replace = os.replace

            def fsync_tree(path):
                events.append(("tree", Path(path).name))
                return original_tree(path)

            def fsync_directory(path):
                events.append(("directory", Path(path).name))
                return original_directory(path)

            def replace(source_path, destination_path):
                events.append(("rename", Path(destination_path).parent.name))
                return original_replace(source_path, destination_path)

            with patch.object(registry_module, "_fsync_tree", side_effect=fsync_tree), \
                 patch.object(registry_module, "_fsync_directory", side_effect=fsync_directory), \
                 patch.object(registry_module.os, "replace", side_effect=replace):
                register_version_package(registry, source)

            tree_index = next(i for i, event in enumerate(events) if event[0] == "tree")
            rename_index = next(i for i, event in enumerate(events) if event[0] == "rename")
            package_directory_fsync = next(
                i for i, event in enumerate(events)
                if i > rename_index and event == ("directory", "packages")
            )
            self.assertLess(tree_index, rename_index)
            self.assertLess(rename_index, package_directory_fsync)

    def test_new_event_journal_creation_fsyncs_registry_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.mkdir()
            with patch.object(registry_module, "_fsync_directory") as sync_directory:
                _append_event(root, "REGISTERED", {"package_sha256": "a" * 64})
            sync_directory.assert_called_once_with(root)

    def test_registration_recovers_package_published_before_journal_append(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            registry = root / "registry"
            fixture = NativeVersionPackageTests()
            metadata, paths = fixture.make_package(source)
            package = build_version_package(source, metadata=metadata, artifacts=paths)
            with patch.object(registry_module, "_append_event", side_effect=RuntimeError("simulated crash")):
                with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                    register_version_package(registry, source)

            package_path = registry / "packages" / package["package_sha256"]
            self.assertTrue(package_path.is_dir())
            recovered = register_version_package(registry, source)
            self.assertTrue(recovered["already_registered"])
            self.assertTrue(recovered["registration_recovered"])
            report = verify_version_registry(registry)
            self.assertEqual(report["integrity"], "VERIFIED")
            self.assertEqual(report["registered_package_count"], 1)

    def test_registration_is_content_addressed_idempotent_and_copy_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest, source, registered_path = self.make_registered(
                root / "source", root / "registry", "one",
            )
            second = register_version_package(root / "registry", source)
            self.assertTrue(second["already_registered"])
            (source / "model.pt").write_bytes(b"source changed after registration")
            active_path = Path(registered_path)
            self.assertTrue((active_path / "model.pt").is_file())
            report = verify_version_registry(root / "registry")
            self.assertEqual(report["integrity"], "VERIFIED")
            self.assertEqual(report["active_package_sha256"], None)
            self.assertEqual(digest, second["package_sha256"])

    def test_promotion_uses_cas_and_active_pointer_is_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest, _, _ = self.make_registered(root / "source", root / "registry", "one")
            result = promote_version(
                root / "registry", digest,
                expected_active_sha256=None, reason="initial controlled promotion",
            )
            self.assertTrue(result["changed"])
            self.assertEqual(result["active"]["generation"], 1)
            active = get_active_version(root / "registry")
            self.assertEqual(active["manifest"]["package_sha256"], digest)
            with self.assertRaisesRegex(RuntimeError, "compare-and-swap"):
                promote_version(
                    root / "registry", digest,
                    expected_active_sha256="f" * 64, reason="stale writer",
                )
            report = verify_version_registry(root / "registry")
            self.assertEqual(report["active_generation"], 1)
            self.assertFalse(report["pending_promotion_commit"])

    def test_rollback_is_a_new_audited_generation_not_history_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, _, _ = self.make_registered(root / "source-a", root / "registry", "one")
            second, _, _ = self.make_registered(root / "source-b", root / "registry", "two")
            promote_version(
                root / "registry", first, expected_active_sha256=None,
                reason="initial release",
            )
            promote_version(
                root / "registry", second, expected_active_sha256=first,
                reason="candidate passed independent review",
            )
            rolled = rollback_version(
                root / "registry", first, expected_active_sha256=second,
                reason="retention sentinel regression",
            )
            self.assertEqual(rolled["active"]["generation"], 3)
            self.assertEqual(rolled["active"]["operation"], "ROLLBACK")
            report = verify_version_registry(root / "registry")
            self.assertEqual(report["active_package_sha256"], first)
            self.assertEqual(report["event_count"], 8)

    def test_pending_intent_is_reconciled_after_pointer_swap_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, _, _ = self.make_registered(root / "source-a", root / "registry", "one")
            second, _, _ = self.make_registered(root / "source-b", root / "registry", "two")
            registry = root / "registry"
            intent = {
                "from_package_sha256": None,
                "to_package_sha256": first,
                "generation": 1,
                "operation": "PROMOTE",
                "reason": "simulated crash recovery",
            }
            _append_event(registry, "PROMOTION_INTENT", intent)
            _write_pointer(registry, {
                "schema": "adgi-training-version-registry-v1",
                "generation": 1,
                "package_sha256": first,
                "previous_package_sha256": None,
                "operation": "PROMOTE",
                "reason": "simulated crash recovery",
            })
            self.assertTrue(verify_version_registry(registry)["pending_promotion_commit"])
            promote_version(
                registry, second, expected_active_sha256=first,
                reason="next operation triggers recovery",
            )
            report = verify_version_registry(registry)
            self.assertFalse(report["pending_promotion_commit"])
            self.assertEqual(report["active_package_sha256"], second)

    def test_intent_before_pointer_can_be_explicitly_aborted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest, _, _ = self.make_registered(root / "source", root / "registry", "one")
            registry = root / "registry"
            intent = {
                "from_package_sha256": None,
                "to_package_sha256": digest,
                "generation": 1,
                "operation": "PROMOTE",
                "reason": "simulated crash before pointer swap",
            }
            _append_event(registry, "PROMOTION_INTENT", intent)
            aborted = abort_pending_promotion(
                registry, expected_active_sha256=None,
                reason="operator confirmed pointer was not changed",
            )
            self.assertTrue(aborted["aborted"])
            self.assertEqual(aborted["event"]["event_type"], "PROMOTION_ABORTED")
            report = verify_version_registry(registry)
            self.assertIsNone(report["active_package_sha256"])
            self.assertFalse(report["pending_promotion_commit"])
            promoted = promote_version(
                registry, digest, expected_active_sha256=None,
                reason="new explicit promotion after audited abort",
            )
            self.assertTrue(promoted["changed"])
            self.assertEqual(verify_version_registry(registry)["active_package_sha256"], digest)

    def test_registry_event_append_handles_injected_short_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / "registry"
            registry.mkdir()
            original_write = __import__("os").write
            first = {"value": True}

            def short_once(fd, data):
                if first["value"] and len(data) > 1:
                    first["value"] = False
                    return original_write(fd, data[: max(1, len(data) // 2)])
                return original_write(fd, data)

            with patch("adgi.native_version_registry.os.write", side_effect=short_once):
                _append_event(registry, "REGISTERED", {"package_sha256": "a" * 64})
            events = __import__("adgi.native_version_registry", fromlist=["_read_events"])._read_events(registry)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_type"], "REGISTERED")

    def test_event_journal_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest, _, _ = self.make_registered(root / "source", root / "registry", "one")
            promote_version(
                root / "registry", digest, expected_active_sha256=None,
                reason="initial release",
            )
            journal = root / "registry" / "events.jsonl"
            lines = journal.read_text(encoding="utf-8").splitlines()
            lines[0] = lines[0].replace("REGISTERED", "REG1STERED")
            journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify_version_registry(root / "registry")

    def test_registry_verifies_inactive_registered_package_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, first_path = self.make_registered(root / "source-a", root / "registry", "one")
            _, _, second_path = self.make_registered(root / "source-b", root / "registry", "two")
            (Path(second_path) / "model.pt").write_bytes(b"tampered inactive package")
            with self.assertRaisesRegex(ValueError, "integrity mismatch: model_checkpoint"):
                verify_version_registry(root / "registry")

    def test_registry_rejects_malformed_package_digest_before_path_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
                promote_version(
                    directory, "../outside", expected_active_sha256=None,
                    reason="path traversal must fail before lookup",
                )

    def test_registry_rejects_unregistered_target_and_missing_rollback_cas(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "registry"
            with self.assertRaises(FileNotFoundError):
                promote_version(
                    root, "a" * 64, expected_active_sha256=None,
                    reason="must be registered first",
                )
            with self.assertRaisesRegex(ValueError, "expected current active"):
                rollback_version(
                    root, "a" * 64, expected_active_sha256="",
                    reason="invalid rollback",
                )


if __name__ == "__main__":
    unittest.main()
