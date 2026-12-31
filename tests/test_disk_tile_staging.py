import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from adgi.bounded_tile_cache import BoundedTileCache
from adgi.disk_generation_store import DiskTensorGenerationStore
from adgi.disk_tile_cache_adapter import cache_tile_key, publish_cached_tiles
from adgi.disk_tile_staging import DiskTileStagingArea



import multiprocessing
import threading


def _write_staging_tile_in_process(root, key, value, ready, start):
    area = DiskTileStagingArea(root, base_generation=0, max_bytes=100_000)
    ready.put(key)
    start.wait(5)
    area[key] = torch.tensor([value, value + 1.0], dtype=torch.float32)


def _write_staging_tile_after_signal(root, key, ready, start, written):
    area = DiskTileStagingArea(root, base_generation=0, max_bytes=100_000)
    ready.put("ready")
    start.wait(10)
    area[key] = torch.tensor([30.0, 31.0], dtype=torch.float32)
    written.set()


def _crash_publish_cached_tiles(store_root, stage_root, phase, entered):
    store = DiskTensorGenerationStore(store_root, tile_numel=2)
    stage = DiskTileStagingArea(stage_root, base_generation=0, max_bytes=100_000)
    cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()

    def stop_at_phase(name):
        if name == phase:
            entered.set()
            threading.Event().wait(30)

    publish_cached_tiles(cache, store, step=1, expected_parent=0,
                         staged_tiles=stage, stage_hook=stop_at_phase)


class DiskTileStagingAreaTests(unittest.TestCase):
    def test_initial_index_must_fit_staging_quota(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "quota exceeded"):
                DiskTileStagingArea(directory, base_generation=0, max_bytes=1)
            self.assertFalse((Path(directory) / "STAGING.json").exists())


    def test_independent_instances_refresh_index_before_each_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            first = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            second = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            key_a = cache_tile_key("moment_m", 0)
            key_b = cache_tile_key("moment_m", 2)
            first[key_a] = torch.tensor([1.0, 2.0])
            second[key_b] = torch.tensor([3.0, 4.0])
            self.assertEqual(set(first.keys()), {key_a, key_b})
            self.assertTrue(torch.equal(first[key_a], torch.tensor([1.0, 2.0])))
            self.assertTrue(torch.equal(second[key_b], torch.tensor([3.0, 4.0])))
            self.assertEqual(len(list(Path(directory).glob("*.tile"))), 2)

    def test_concurrent_process_writers_preserve_both_index_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Queue()
            start = ctx.Event()
            keys = [cache_tile_key("moment_m", 0), cache_tile_key("moment_m", 2)]
            workers = [
                ctx.Process(target=_write_staging_tile_in_process,
                            args=(directory, key, float(index + 1), ready, start))
                for index, key in enumerate(keys)
            ]
            for worker in workers:
                worker.start()
            try:
                announced = {ready.get(timeout=10) for _ in workers}
                self.assertEqual(announced, set(keys))
                start.set()
                for worker in workers:
                    worker.join(15)
                    self.assertEqual(worker.exitcode, 0)
            finally:
                start.set()
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(5)
            reopened = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            self.assertEqual(set(reopened.keys()), set(keys))
            self.assertTrue(torch.equal(reopened[keys[0]], torch.tensor([1.0, 2.0])))
            self.assertTrue(torch.equal(reopened[keys[1]], torch.tensor([2.0, 3.0])))
            self.assertEqual(len(list(Path(directory).glob("*.tile"))), 2)

    def test_restart_preserves_tiles_and_generation_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=7, max_bytes=100_000)
            key = cache_tile_key("moment_m", 4)
            value = torch.tensor([1.5, 2.5], dtype=torch.float32)
            area[key] = value
            reopened = DiskTileStagingArea(directory, base_generation=7, max_bytes=100_000)
            self.assertEqual(reopened.base_generation, 7)
            self.assertTrue(torch.equal(reopened[key], value))
            with self.assertRaisesRegex(RuntimeError, "different base generation"):
                DiskTileStagingArea(directory, base_generation=8, max_bytes=100_000)

    def test_quota_overflow_preserves_existing_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            first_key = cache_tile_key("moment_m", 0)
            first = torch.tensor([1.0, 2.0])
            area[first_key] = first
            limit = area.total_bytes + 1
            constrained = DiskTileStagingArea(directory, base_generation=0, max_bytes=limit)
            with self.assertRaisesRegex(OSError, "quota exceeded"):
                constrained[cache_tile_key("moment_m", 2)] = torch.tensor([3.0, 4.0])
            self.assertEqual(list(constrained), [first_key])
            self.assertTrue(torch.equal(constrained[first_key], first))

    def test_duplicate_replacement_is_atomic_and_quota_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=2, max_bytes=100_000)
            key = cache_tile_key("moment_v", 0)
            original = torch.tensor([1.0])
            area[key] = original
            limit = area.total_bytes + 1
            constrained = DiskTileStagingArea(directory, base_generation=2, max_bytes=limit)
            with self.assertRaisesRegex(OSError, "quota exceeded"):
                constrained[key] = torch.ones(128)
            self.assertTrue(torch.equal(constrained[key], original))
            constrained[key] = torch.tensor([9.0])
            self.assertTrue(torch.equal(constrained[key], torch.tensor([9.0])))

    def test_index_commit_failure_preserves_previous_staged_value(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            original = torch.tensor([1.0, 2.0])
            area[key] = original
            prior_total = area.total_bytes
            with patch("adgi.disk_tile_staging._atomic_json", side_effect=OSError("injected index failure")):
                with self.assertRaisesRegex(OSError, "index failure"):
                    area[key] = torch.tensor([8.0, 9.0])
            self.assertEqual(area.total_bytes, prior_total)
            # This injected failure occurs before index replacement. The
            # old on-disk index proves the new payload is unreferenced, so it
            # is safe to remove immediately.
            self.assertEqual(len(list(Path(directory).glob("*.tile"))), 1)
            reopened = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            self.assertTrue(torch.equal(reopened[key], original))
            self.assertEqual(len(list(Path(directory).glob("*.tile"))), 1)
    def test_directory_fsync_failure_after_index_replace_keeps_referenced_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([8.0, 9.0])
            real_fsync = __import__("os").fsync
            calls = {"count": 0}

            def fail_directory_fsync(fd):
                calls["count"] += 1
                # Tile payload fsync, then index temp-file fsync, then
                # directory fsync after the index has already been replaced.
                if calls["count"] == 3:
                    raise OSError("injected directory fsync failure")
                return real_fsync(fd)

            with patch("adgi.disk_tile_staging.os.fsync", side_effect=fail_directory_fsync):
                with self.assertRaisesRegex(OSError, "directory fsync failure"):
                    area[key] = value

            reopened = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            self.assertIn(key, reopened)
            self.assertTrue(torch.equal(reopened[key], value))

    def test_eviction_writer_failure_keeps_tile_dirty_and_retryable(self):
        writes = []
        failures = {"remaining": 1}
        backing = {}
        def writer(key, tensor):
            if failures["remaining"]:
                failures["remaining"] -= 1
                raise OSError("injected staging writer failure")
            backing[key] = tensor.clone()
            writes.append(key)
        cache = BoundedTileCache(max_bytes=8, loader=lambda key: torch.zeros(2), writer=writer)
        key_a = cache_tile_key("moment_m", 0)
        key_b = cache_tile_key("moment_m", 2)
        cache.write(key_a, torch.tensor([3.0, 4.0]))
        with self.assertRaisesRegex(OSError, "writer failure"):
            cache.read(key_b)
        self.assertEqual(cache.resident_tiles, 1)
        self.assertEqual(cache.resident_bytes, 8)
        self.assertTrue(torch.equal(cache.read(key_a), torch.tensor([3.0, 4.0])))
        self.assertEqual(backing, {})
        cache.read(key_b)
        self.assertIn(key_a, backing)
        self.assertEqual(writes, [key_a])
    def test_corrupt_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=1, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            area[key] = torch.tensor([1.0, 2.0])
            path = Path(directory) / area._index["tiles"][key]["file"]
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "size mismatch|checksum mismatch"):
                area[key]

    def test_rewriting_repairs_corrupt_content_addressed_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=1, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([1.0, 2.0])
            area[key] = value
            payload = Path(directory) / area._index["tiles"][key]["file"]
            payload.write_bytes(b"corrupt")
            area[key] = value
            self.assertTrue(torch.equal(area[key], value))
            area.validate_all()

    def test_rewriting_replaces_symlinked_content_addressed_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            area = DiskTileStagingArea(root, base_generation=1, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([1.0, 2.0])
            area[key] = value
            payload = root / area._index["tiles"][key]["file"]
            external = root / "external.payload"
            external.write_bytes(payload.read_bytes())
            payload.unlink()
            payload.symlink_to(external)
            area[key] = value
            self.assertFalse(payload.is_symlink())
            self.assertTrue(torch.equal(area[key], value))

    def test_reads_and_validation_reject_symlinked_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            area = DiskTileStagingArea(root, base_generation=1, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([1.0, 2.0])
            area[key] = value
            payload = root / area._index["tiles"][key]["file"]
            external = root / "external.payload"
            external.write_bytes(payload.read_bytes())
            payload.unlink()
            payload.symlink_to(external)
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                area[key]
            self.assertTrue(payload.is_symlink())
            reopened = DiskTileStagingArea(root, base_generation=1, max_bytes=100_000)
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                reopened.validate_all()
            self.assertTrue(external.is_file())

    def test_clear_recovers_after_partial_payload_unlink_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            area = DiskTileStagingArea(root, base_generation=3, max_bytes=100_000)
            keys = [cache_tile_key("moment_m", 0), cache_tile_key("moment_m", 2)]
            for index, key in enumerate(keys):
                area[key] = torch.tensor([float(index), float(index + 1)])
            tile_paths = list(root.glob("*.tile"))
            original_unlink = Path.unlink
            failed = {"value": False}

            def fail_one_tile(path, *args, **kwargs):
                if path.suffix == ".tile" and not failed["value"]:
                    failed["value"] = True
                    raise OSError("injected tile unlink failure")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_one_tile):
                with self.assertRaisesRegex(OSError, "injected tile unlink"):
                    area.clear()
            self.assertEqual(len(area), 0)
            self.assertTrue(any(path.exists() for path in tile_paths))
            reopened = DiskTileStagingArea(root, base_generation=3, max_bytes=100_000)
            self.assertEqual(len(reopened), 0)
            self.assertEqual(list(root.glob("*.tile")), [])

    def test_delete_reconciles_memory_after_index_directory_fsync_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            area[key] = torch.tensor([1.0, 2.0])
            original_fsync = __import__("os").fsync
            calls = 0

            def fail_directory_fsync(fd):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected index directory fsync failure")
                return original_fsync(fd)

            with patch("adgi.disk_tile_staging.os.fsync", side_effect=fail_directory_fsync):
                with self.assertRaisesRegex(OSError, "directory fsync"):
                    del area[key]
            self.assertNotIn(key, area)
            reopened = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            self.assertNotIn(key, reopened)

    def test_validate_all_rejects_symlinked_payload(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
            area = DiskTileStagingArea(directory, base_generation=0, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            area[key] = torch.tensor([1.0, 2.0])
            record = area._index["tiles"][key]
            payload = Path(directory) / record["file"]
            outside = Path(external) / "payload.tile"
            outside.write_bytes(payload.read_bytes())
            payload.unlink()
            payload.symlink_to(outside)
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                area.validate_all()

    def test_delete_recovers_after_payload_unlink_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            area = DiskTileStagingArea(root, base_generation=3, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            area[key] = torch.tensor([4.0, 5.0])
            payload = root / area._index["tiles"][key]["file"]
            original_unlink = Path.unlink

            def fail_tile_unlink(path, *args, **kwargs):
                if path.suffix == ".tile":
                    raise OSError("injected delete unlink failure")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_tile_unlink):
                with self.assertRaisesRegex(OSError, "injected delete unlink"):
                    del area[key]
            self.assertNotIn(key, area)
            self.assertTrue(payload.exists())
            reopened = DiskTileStagingArea(root, base_generation=3, max_bytes=100_000)
            self.assertNotIn(key, reopened)
            self.assertFalse(payload.exists())

    def test_clear_removes_staged_tiles_only_when_called(self):
        with tempfile.TemporaryDirectory() as directory:
            area = DiskTileStagingArea(directory, base_generation=3, max_bytes=100_000)
            area[cache_tile_key("moment_m", 0)] = torch.tensor([4.0, 5.0])
            area.clear()
            self.assertEqual(len(area), 0)
            reopened = DiskTileStagingArea(directory, base_generation=3, max_bytes=100_000)
            self.assertEqual(len(reopened), 0)


class DiskTileStagingAdapterTests(unittest.TestCase):
    def test_staging_writer_waits_for_full_generation_publication_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(4, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=0, expected_parent=None)
            stage = DiskTileStagingArea(Path(directory) / "stage", base_generation=0,
                                        max_bytes=100_000)
            first_key = cache_tile_key("moment_m", 0)
            second_key = cache_tile_key("moment_m", 2)
            stage[first_key] = torch.tensor([10.0, 11.0])
            cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()
            entered_publish = threading.Event()
            release_publish = threading.Event()
            writer_attempting = threading.Event()
            writer_done = threading.Event()
            failures = []

            def pause_after_shard(name):
                if name == "after_shard":
                    entered_publish.set()
                    if not release_publish.wait(5):
                        raise TimeoutError("test did not release generation publication")

            def publish():
                try:
                    publish_cached_tiles(cache, store, step=1, expected_parent=0,
                                         staged_tiles=stage, stage_hook=pause_after_shard)
                except Exception as exc:
                    failures.append(exc)

            def concurrent_stage_write():
                writer_attempting.set()
                try:
                    stage[second_key] = torch.tensor([20.0, 21.0])
                except Exception as exc:
                    failures.append(exc)
                finally:
                    writer_done.set()

            publisher = threading.Thread(target=publish)
            publisher.start()
            self.assertTrue(entered_publish.wait(5))
            writer = threading.Thread(target=concurrent_stage_write)
            writer.start()
            self.assertTrue(writer_attempting.wait(5))
            # The writer has started but cannot mutate staging while the
            # publisher owns the multi-operation transaction lease.
            self.assertFalse(writer_done.wait(0.1))
            release_publish.set()
            publisher.join(10)
            writer.join(10)
            self.assertFalse(publisher.is_alive())
            self.assertFalse(writer.is_alive())
            self.assertEqual(failures, [])
            self.assertTrue(writer_done.is_set())

            tensors, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            expected = initial.clone()
            expected[:2] = torch.tensor([10.0, 11.0])
            self.assertTrue(torch.equal(tensors["moment_m"], expected))
            # The write that waited for publication belongs to the new
            # generation's staging owner and is not lost or folded into gen 1.
            self.assertEqual(stage.base_generation, 1)
            self.assertEqual(stage.keys(), (second_key,))
            self.assertTrue(torch.equal(stage[second_key], torch.tensor([20.0, 21.0])))

    def test_process_writer_waits_for_full_generation_publication_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(4, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=0, expected_parent=None)
            stage_root = Path(directory) / "stage"
            stage = DiskTileStagingArea(stage_root, base_generation=0, max_bytes=100_000)
            first_key = cache_tile_key("moment_m", 0)
            second_key = cache_tile_key("moment_m", 2)
            stage[first_key] = torch.tensor([10.0, 11.0])
            cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Queue()
            start = ctx.Event()
            written = ctx.Event()
            process = ctx.Process(target=_write_staging_tile_after_signal,
                                  args=(str(stage_root), second_key, ready, start, written))
            entered_publish = threading.Event()
            release_publish = threading.Event()
            failures = []

            def pause_after_shard(name):
                if name == "after_shard":
                    entered_publish.set()
                    if not release_publish.wait(5):
                        raise TimeoutError("test did not release generation publication")

            def publish():
                try:
                    publish_cached_tiles(cache, store, step=1, expected_parent=0,
                                         staged_tiles=stage, stage_hook=pause_after_shard)
                except Exception as exc:
                    failures.append(exc)

            publisher = None
            process.start()
            try:
                self.assertEqual(ready.get(timeout=10), "ready")
                publisher = threading.Thread(target=publish)
                publisher.start()
                self.assertTrue(entered_publish.wait(5))
                start.set()
                # The child is now attempting its mapping write but must wait
                # for the transaction's process-wide flock lease to be released.
                self.assertFalse(written.wait(0.2))
                release_publish.set()
                self.assertTrue(written.wait(10))
                process.join(10)
                publisher.join(10)
                self.assertEqual(process.exitcode, 0)
                self.assertFalse(publisher.is_alive())
                self.assertEqual(failures, [])

                tensors, manifest = store.load_current()
                self.assertEqual(manifest["generation"], 1)
                expected = initial.clone()
                expected[:2] = torch.tensor([10.0, 11.0])
                self.assertTrue(torch.equal(tensors["moment_m"], expected))
                reopened = DiskTileStagingArea(stage_root, base_generation=1,
                                               max_bytes=100_000)
                self.assertEqual(reopened.keys(), (second_key,))
                self.assertTrue(torch.equal(reopened[second_key],
                                            torch.tensor([30.0, 31.0])))
            finally:
                release_publish.set()
                if publisher is not None:
                    publisher.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join(5)

    def test_forced_process_termination_recovers_publication_and_staging(self):
        phases = ("after_shard", "after_generation_rename",
                  "after_current_temp", "after_current_replace")
        for phase in phases:
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                store_root = root / "store"
                stage_root = root / "stage"
                store = DiskTensorGenerationStore(store_root, tile_numel=2)
                initial = torch.arange(4, dtype=torch.float32)
                store.publish({"moment_m": initial}, step=0, expected_parent=None)
                stage = DiskTileStagingArea(stage_root, base_generation=0, max_bytes=100_000)
                key = cache_tile_key("moment_m", 0)
                staged_value = torch.tensor([70.0, 71.0], dtype=torch.float32)
                stage[key] = staged_value

                ctx = multiprocessing.get_context("spawn")
                entered = ctx.Event()
                process = ctx.Process(
                    target=_crash_publish_cached_tiles,
                    args=(str(store_root), str(stage_root), phase, entered),
                )
                process.start()
                try:
                    self.assertTrue(entered.wait(15), f"publisher did not reach {phase}")
                    process.kill()
                    process.join(10)
                    self.assertFalse(process.is_alive())
                    self.assertIsNotNone(process.exitcode)
                    self.assertNotEqual(process.exitcode, 0)

                    # Reopening the staging map must prove the dead process no
                    # longer owns its flock lease.
                    reopened = DiskTileStagingArea(
                        stage_root, base_generation=0, max_bytes=100_000
                    )
                    current = store.current_generation_metadata()[1]["generation"]
                    cache = type("CleanCache", (), {
                        "flush_transaction": lambda self, callback: False
                    })()
                    if phase == "after_current_replace":
                        self.assertEqual(current, 1)
                        self.assertEqual(reopened.keys(), (key,))
                        generation = publish_cached_tiles(
                            cache, store, step=1, expected_parent=1,
                            staged_tiles=reopened,
                        )
                        self.assertEqual(generation, 1)
                    else:
                        self.assertEqual(current, 0)
                        self.assertEqual(reopened.keys(), (key,))
                        self.assertTrue(torch.equal(reopened[key], staged_value))
                        generation = publish_cached_tiles(
                            cache, store, step=1, expected_parent=0,
                            staged_tiles=reopened,
                        )
                        self.assertEqual(generation, 1)

                    self.assertEqual(len(reopened), 0)
                    self.assertEqual(reopened.base_generation, 1)
                    loaded, manifest = store.load_current()
                    self.assertEqual(manifest["generation"], 1)
                    expected = initial.clone()
                    expected[:2] = staged_value
                    self.assertTrue(torch.equal(loaded["moment_m"], expected))
                    self.assertEqual(
                        sorted(path.name for path in store.generations.iterdir()
                               if path.is_dir() and path.name.startswith("gen-")),
                        ["gen-00000000000000000000", "gen-00000000000000000001"],
                    )
                    self.assertEqual(
                        list(store.generations.glob(".gen-*.tmp")), []
                    )
                    self.assertEqual(list(store.root.glob(".CURRENT.*.tmp")), [])
                finally:
                    if process.is_alive():
                        process.kill()
                        process.join(5)

    def test_generation_commit_streams_stage_and_clears_it(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            stage = DiskTileStagingArea(Path(directory) / "stage", base_generation=0,
                                        max_bytes=100_000)
            stage[cache_tile_key("moment_m", 2)] = torch.tensor([22.0, 23.0])
            cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()
            generation = publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                               staged_tiles=stage)
            self.assertEqual(generation, 1)
            self.assertEqual(len(stage), 0)
            self.assertEqual(stage.base_generation, 1)
            tensors, _ = store.load_current()
            expected = initial.clone()
            expected[2:4] = torch.tensor([22.0, 23.0])
            self.assertTrue(torch.equal(tensors["moment_m"], expected))

    def test_multiple_update_rounds_survive_eviction_staging_and_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(6, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=0, expected_parent=None)
            stage = DiskTileStagingArea(Path(directory) / "stage", base_generation=0,
                                        max_bytes=100_000)

            def load(key):
                if key in stage:
                    return stage[key]
                for record in store.iter_current_tiles():
                    if cache_tile_key(record["key"], record["start"]) == key:
                        return record["tensor"]
                raise KeyError(key)

            cache = BoundedTileCache(max_bytes=8, loader=load, writer=lambda key, value: stage.__setitem__(key, value))
            # Simulate two optimizer update rounds. The one-tile RAM budget
            # forces dirty tiles to disk between accesses and across rounds.
            for increment in (1.0, 2.0):
                for start in (0, 2, 4):
                    key = cache_tile_key("moment_m", start)
                    value = cache.read(key)
                    cache.write(key, value + increment)
            self.assertLessEqual(cache.resident_bytes, cache.max_bytes)
            self.assertGreater(len(stage), 0)
            generation = publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                               staged_tiles=stage)
            self.assertEqual(generation, 1)
            self.assertEqual(len(stage), 0)
            self.assertEqual(stage.base_generation, 1)
            tensors, manifest = store.load_current()
            self.assertEqual(manifest["parent_generation"], 0)
            self.assertTrue(torch.equal(tensors["moment_m"], initial + 3.0))

            # Reuse the cache after publication and commit a second generation.
            for increment in (4.0, 8.0):
                for start in (0, 2, 4):
                    key = cache_tile_key("moment_m", start)
                    cache.write(key, cache.read(key) + increment)
            generation2 = publish_cached_tiles(cache, store, step=4, expected_parent=1,
                                                staged_tiles=stage)
            tensors2, manifest2 = store.load_current()
            self.assertEqual(generation2, 2)
            self.assertEqual(manifest2["parent_generation"], 1)
            self.assertTrue(torch.equal(tensors2["moment_m"], initial + 15.0))
            self.assertEqual(stage.base_generation, 2)
            self.assertEqual(len(stage), 0)

    def test_multiround_update_survives_precommit_faults_and_retry(self):
        for fault_stage in ("after_shard", "after_manifest", "after_generation_rename", "after_current_temp"):
            with self.subTest(fault_stage=fault_stage), tempfile.TemporaryDirectory() as directory:
                store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
                initial = torch.arange(6, dtype=torch.float32)
                store.publish({"moment_m": initial}, step=0, expected_parent=None)
                stage = DiskTileStagingArea(Path(directory) / "stage", base_generation=0,
                                            max_bytes=100_000)
                def load(key):
                    if key in stage:
                        return stage[key]
                    for record in store.iter_current_tiles():
                        if cache_tile_key(record["key"], record["start"]) == key:
                            return record["tensor"]
                    raise KeyError(key)
                cache = BoundedTileCache(max_bytes=8, loader=load,
                    writer=lambda key, value: stage.__setitem__(key, value))
                for increment in (1.0, 2.0):
                    for start in (0, 2, 4):
                        key = cache_tile_key("moment_m", start)
                        cache.write(key, cache.read(key) + increment)
                expected = initial + 3.0
                def fail_at(name):
                    if name == fault_stage:
                        raise OSError("injected " + fault_stage)
                with self.assertRaisesRegex(OSError, "injected"):
                    publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                         staged_tiles=stage, stage_hook=fail_at)
                self.assertEqual(store.current_generation_metadata()[1]["generation"], 0)
                self.assertGreater(len(stage), 0)
                generation = publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                                   staged_tiles=stage)
                tensors, manifest = store.load_current()
                self.assertEqual(manifest["parent_generation"], 0)
                self.assertTrue(torch.equal(tensors["moment_m"], expected))
                self.assertEqual(generation, manifest["generation"])
                self.assertEqual(len(stage), 0)
                self.assertEqual(stage.base_generation, generation)
    def test_failed_generation_keeps_disk_stage_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            stage = DiskTileStagingArea(Path(directory) / "stage", base_generation=0,
                                        max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([40.0, 41.0])
            stage[key] = value
            cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()

            def fail(stage_name):
                if stage_name == "after_manifest":
                    raise OSError("injected staging publish failure")

            with self.assertRaisesRegex(OSError, "injected staging"):
                publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                     staged_tiles=stage, stage_hook=fail)
            self.assertIn(key, stage)
            self.assertEqual(store.current_generation_metadata()[1]["generation"], 0)
            self.assertEqual(
                publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                     staged_tiles=stage), 1
            )
            self.assertEqual(len(stage), 0)


    def test_reconciliation_rejects_generation_more_than_one_step_ahead(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            stage = DiskTileStagingArea(Path(directory) / "stage", base_generation=0,
                                        max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([60.0, 61.0])
            stage[key] = value
            # Simulate the staged values becoming visible in generation 1.
            updated = initial.clone()
            updated[:2] = value
            store.publish({"moment_m": updated}, step=2, expected_parent=0)
            # A later unrelated generation means the old staging owner cannot
            # be reconciled merely because its one tile still happens to match.
            store.publish({"moment_m": updated + 1}, step=3, expected_parent=1)
            cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()
            with self.assertRaisesRegex(RuntimeError, "immediately preceding generation"):
                publish_cached_tiles(cache, store, step=4, expected_parent=2, staged_tiles=stage)
    def test_post_pointer_error_reconciles_staged_tiles_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(Path(directory) / "store", tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            stage_root = Path(directory) / "stage"
            stage = DiskTileStagingArea(stage_root, base_generation=0, max_bytes=100_000)
            key = cache_tile_key("moment_m", 0)
            value = torch.tensor([70.0, 71.0])
            stage[key] = value
            cache = type("CleanCache", (), {"flush_transaction": lambda self, callback: False})()

            def fail_after_pointer(stage_name):
                if stage_name == "after_current_replace":
                    raise OSError("injected post-pointer failure")

            with self.assertRaisesRegex(OSError, "post-pointer"):
                publish_cached_tiles(cache, store, step=2, expected_parent=0,
                                     staged_tiles=stage, stage_hook=fail_after_pointer)
            self.assertEqual(store.current_generation_metadata()[1]["generation"], 1)
            self.assertIn(key, stage)

            reopened = DiskTileStagingArea(stage_root, base_generation=0, max_bytes=100_000)
            generation = publish_cached_tiles(cache, store, step=2, expected_parent=1,
                                               staged_tiles=reopened)
            self.assertEqual(generation, 1)
            self.assertEqual(len(reopened), 0)
            self.assertEqual(reopened.base_generation, 1)

if __name__ == "__main__":
    unittest.main()
