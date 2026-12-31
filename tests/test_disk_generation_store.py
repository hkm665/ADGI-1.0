import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.disk_generation_store import DiskTensorGenerationStore


def _kill_gc_after_partial_generation_unlink(root, entered):
    import threading
    from unittest.mock import patch
    import adgi.disk_generation_store as generation_module

    real_rmtree = generation_module.shutil.rmtree

    def pause_after_unlink(path, *args, **kwargs):
        victim = next((Path(path).glob("*.pt")), None)
        if victim is not None:
            victim.unlink()
        entered.set()
        threading.Event().wait(30)
        return real_rmtree(path, *args, **kwargs)

    store = DiskTensorGenerationStore(root, tile_numel=2)
    with patch("adgi.disk_generation_store.shutil.rmtree",
               side_effect=pause_after_unlink):
        store.collect_garbage(keep_latest=1)


class DiskTensorGenerationStoreTests(unittest.TestCase):
    def test_round_trip_and_parent_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=4)
            first = {"moment_m": torch.arange(11, dtype=torch.float32).reshape(1, 11),
                     "moment_v": torch.arange(6, dtype=torch.float64),
                     "scalar": torch.tensor(2.5, dtype=torch.float32)}
            self.assertEqual(store.publish(first, step=12, expected_parent=None), 0)
            restored, manifest = store.load_current()
            self.assertEqual(manifest["step"], 12)
            for key in first:
                self.assertTrue(torch.equal(restored[key], first[key]))
            second = {"moment_m": first["moment_m"] + 1}
            self.assertEqual(store.publish(second, step=13, expected_parent=0), 1)
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["parent_generation"], 0)
            self.assertTrue(torch.equal(loaded["moment_m"], second["moment_m"]))

    def test_rejects_stale_writer_without_changing_current(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=3)
            store.publish({"m": torch.ones(5)}, step=1, expected_parent=None)
            with self.assertRaisesRegex(RuntimeError, "generation conflict"):
                store.publish({"m": torch.zeros(5)}, step=2, expected_parent=None)
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 0)
            self.assertTrue(torch.equal(loaded["m"], torch.ones(5)))

    def test_corrupt_shard_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=4)
            store.publish({"m": torch.arange(9, dtype=torch.float32)}, step=3,
                          expected_parent=None)
            generation_dir = Path(directory) / "generations" / "gen-00000000000000000000"
            manifest = json.loads((generation_dir / "manifest.json").read_text())
            shard = generation_dir / manifest["tensors"]["m"]["shards"][0]["file"]
            shard.write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                store.load_current()

    def test_unpublished_orphan_is_not_selected_and_identifier_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(3)}, step=1, expected_parent=None)
            orphan = Path(directory) / "generations" / "gen-00000000000000000001"
            orphan.mkdir()
            (orphan / "partial").write_text("incomplete")
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 0)
            self.assertEqual(store.publish({"m": torch.zeros(3)}, step=2,
                                           expected_parent=0), 2)
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 2)
            self.assertTrue(torch.equal(loaded["m"], torch.zeros(3)))


    def test_pre_publication_failures_keep_previous_current(self):
        failure_stages = ("after_shard", "after_manifest",
                          "after_generation_rename", "after_current_temp")
        for failure_stage in failure_stages:
            with self.subTest(stage=failure_stage), tempfile.TemporaryDirectory() as directory:
                store = DiskTensorGenerationStore(directory, tile_numel=2)
                store.publish({"m": torch.ones(5)}, step=1, expected_parent=None)

                def fail_at(stage):
                    if stage == failure_stage:
                        raise OSError("injected publication failure")

                with self.assertRaisesRegex(OSError, "injected"):
                    store.publish({"m": torch.zeros(5)}, step=2,
                                  expected_parent=0, stage_hook=fail_at)
                loaded, manifest = store.load_current()
                self.assertEqual(manifest["generation"], 0)
                self.assertTrue(torch.equal(loaded["m"], torch.ones(5)))

    def test_failure_after_current_replace_means_new_generation_is_committed(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(5)}, step=1, expected_parent=None)

            def fail_after_commit(stage):
                if stage == "after_current_replace":
                    raise OSError("injected post-commit failure")

            with self.assertRaisesRegex(OSError, "post-commit"):
                store.publish({"m": torch.zeros(5)}, step=2,
                              expected_parent=0, stage_hook=fail_after_commit)
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.zeros(5)))

    def test_invalid_current_digest_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(3)}, step=1, expected_parent=None)
            pointer = Path(directory) / "CURRENT"
            pointer.write_text(json.dumps({"generation": 0, "manifest_sha256": "0" * 64}))
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                store.load_current()

    def test_rejects_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                DiskTensorGenerationStore(directory, tile_numel=0)
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            with self.assertRaises(ValueError):
                store.publish({"../escape": torch.ones(2)}, step=0, expected_parent=None)
            with self.assertRaises(ValueError):
                store.publish({"m": torch.ones(2)}, step=True, expected_parent=None)
            with self.assertRaises(ValueError):
                store.publish({"m": torch.empty(0)}, step=0, expected_parent=None)
            with self.assertRaises(ValueError):
                store.publish({"m": torch.ones(2)}, step=0, expected_parent=True)
            with self.assertRaises(ValueError):
                store.publish({"m": torch.ones(4)[::2]}, step=0, expected_parent=None)


    def test_incremental_publish_hardlinks_unchanged_parent_shards(self):
        from adgi.disk_generation_store import _tensor_checksum_for_disk

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            original = torch.arange(8, dtype=torch.float32)
            metadata = {"m": {"shape": (8,), "dtype": torch.float32, "numel": 8}}

            def records(value):
                for start in range(0, value.numel(), 2):
                    tile = value[start:start + 2].contiguous()
                    yield {
                        "key": "m", "shape": (8,), "dtype": torch.float32,
                        "numel": 8, "start": start, "end": start + tile.numel(),
                        "tensor": tile, "sha256": _tensor_checksum_for_disk(tile),
                    }

            self.assertEqual(store.publish_tiles(
                records(original), tensor_metadata=metadata, step=1, expected_parent=None
            ), 0)
            first_dir = Path(directory) / "generations" / "gen-00000000000000000000"
            first_manifest = json.loads((first_dir / "manifest.json").read_text())
            changed = original.clone()
            changed[2:4] = torch.tensor([99.0, 100.0])
            self.assertEqual(store.publish_tiles(
                records(changed), tensor_metadata=metadata, step=2, expected_parent=0
            ), 1)

            second_dir = Path(directory) / "generations" / "gen-00000000000000000001"
            second_manifest = json.loads((second_dir / "manifest.json").read_text())
            summary = second_manifest["storage_summary"]
            self.assertEqual(summary["reused_parent_shards"], 3)
            self.assertEqual(summary["written_shards"], 1)
            for index in (0, 2, 3):
                old_file = first_dir / first_manifest["tensors"]["m"]["shards"][index]["file"]
                new_file = second_dir / second_manifest["tensors"]["m"]["shards"][index]["file"]
                self.assertEqual(old_file.stat().st_ino, new_file.stat().st_ino)
            old_changed = first_dir / first_manifest["tensors"]["m"]["shards"][1]["file"]
            new_changed = second_dir / second_manifest["tensors"]["m"]["shards"][1]["file"]
            self.assertNotEqual(old_changed.stat().st_ino, new_changed.stat().st_ino)

            restored, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(restored["m"], changed))

    def test_incremental_publish_rejects_corrupt_parent_shard_on_reuse(self):
        from adgi.disk_generation_store import _tensor_checksum_for_disk

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            value = torch.arange(4, dtype=torch.float32)
            metadata = {"m": {"shape": (4,), "dtype": torch.float32, "numel": 4}}

            def records():
                for start in (0, 2):
                    tile = value[start:start + 2].contiguous()
                    yield {
                        "key": "m", "shape": (4,), "dtype": torch.float32,
                        "numel": 4, "start": start, "end": start + 2,
                        "tensor": tile, "sha256": _tensor_checksum_for_disk(tile),
                    }

            store.publish_tiles(records(), tensor_metadata=metadata, step=1, expected_parent=None)
            generation_dir = Path(directory) / "generations" / "gen-00000000000000000000"
            shard = generation_dir / "m.00000000.pt"
            shard.write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError, "parent generation shard is corrupt"):
                store.publish_tiles(records(), tensor_metadata=metadata, step=2, expected_parent=0)
            self.assertEqual(store._read_current()[0], 0)

    def test_streaming_tile_publish_and_restore_round_trip(self):
        from adgi.optimizer_state_shards import InMemoryCPUShardStore

        with tempfile.TemporaryDirectory() as directory:
            source = InMemoryCPUShardStore(tile_size=3)
            source.initialize("moment_m", (2, 5), torch.float32)
            source.initialize("moment_v", (2, 5), torch.bfloat16)
            for key in sorted(source._entries):
                entry = source._entries[key]
                for shard in entry["shards"]:
                    start, end = shard["start"], shard["end"]
                    values = torch.arange(start, end, dtype=entry["dtype"])
                    source.write_tile(key, start, end, values + len(key))
            store = DiskTensorGenerationStore(directory, tile_numel=3)
            generation = store.publish_tiles(source.iter_tiles(), tensor_metadata={key: {"shape": entry["shape"], "dtype": entry["dtype"], "numel": entry["numel"]}
                                  for key, entry in source._entries.items()}, step=7, expected_parent=None)
            self.assertEqual(generation, 0)

            restored = InMemoryCPUShardStore.from_tiles(3, store.iter_current_tiles())
            self.assertEqual(set(restored._entries), set(source._entries))
            for key in source._entries:
                for shard in source._entries[key]["shards"]:
                    start, end = shard["start"], shard["end"]
                    self.assertTrue(torch.equal(source.read_tile(key, start, end),
                                                restored.read_tile(key, start, end)))

    def test_streaming_tile_publish_rejects_bad_stream_without_replacing_current(self):
        from adgi.optimizer_state_shards import InMemoryCPUShardStore

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(5)}, step=1, expected_parent=None)
            source = InMemoryCPUShardStore(tile_size=2)
            source.initialize("m", (5,), torch.float32)
            records = list(source.iter_tiles())
            records[-1]["sha256"] = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                store.publish_tiles(iter(records), tensor_metadata={key: {"shape": entry["shape"], "dtype": entry["dtype"], "numel": entry["numel"]}
                                  for key, entry in source._entries.items()}, step=2, expected_parent=0)
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 0)
            self.assertTrue(torch.equal(loaded["m"], torch.ones(5)))

    def test_streaming_tile_restore_rejects_late_corruption(self):
        from adgi.optimizer_state_shards import InMemoryCPUShardStore

        with tempfile.TemporaryDirectory() as directory:
            source = InMemoryCPUShardStore(tile_size=2)
            source.initialize("m", (5,), torch.float32)
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish_tiles(source.iter_tiles(), tensor_metadata={key: {"shape": entry["shape"], "dtype": entry["dtype"], "numel": entry["numel"]}
                                  for key, entry in source._entries.items()}, step=1, expected_parent=None)
            generation_dir = Path(directory) / "generations" / "gen-00000000000000000000"
            shard_path = generation_dir / "m.00000002.pt"
            shard_path.write_bytes(b"tampered")
            existing = InMemoryCPUShardStore(tile_size=1)
            existing.initialize("existing", (2,), torch.float32)
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                InMemoryCPUShardStore.from_tiles(2, store.iter_current_tiles())
            self.assertEqual(set(existing._entries), {"existing"})



    def test_large_tile_stream_never_uses_full_tensor_concatenation(self):
        from unittest.mock import patch
        from adgi.optimizer_state_shards import InMemoryCPUShardStore

        tile_size = 128
        source = InMemoryCPUShardStore(tile_size=tile_size)
        source.initialize("moment_m", (4096,), torch.float32)
        source.initialize("moment_v", (4096,), torch.float32)
        for key in sorted(source._entries):
            entry = source._entries[key]
            for shard in entry["shards"]:
                start, end = shard["start"], shard["end"]
                source.write_tile(key, start, end,
                                  torch.arange(start, end, dtype=torch.float32))

        metadata = {
            key: {"shape": entry["shape"], "dtype": entry["dtype"], "numel": entry["numel"]}
            for key, entry in source._entries.items()
        }
        with tempfile.TemporaryDirectory() as directory:
            disk = DiskTensorGenerationStore(directory, tile_numel=tile_size)
            # Both publication and candidate restore must operate on bounded
            # tile payloads; neither path may concatenate whole moment tensors.
            with patch("torch.cat", side_effect=AssertionError("full tensor concatenation forbidden")):
                disk.publish_tiles(source.iter_tiles(), tensor_metadata=metadata,
                                   step=11, expected_parent=None)
                restored = InMemoryCPUShardStore.from_tiles(tile_size, disk.iter_current_tiles())

            self.assertEqual(set(restored._entries), set(source._entries))
            manifest = json.loads((Path(directory) / "generations" /
                                   "gen-00000000000000000000" / "manifest.json").read_text())
            for key in metadata:
                shards = manifest["tensors"][key]["shards"]
                self.assertEqual(len(shards), 32)
                self.assertTrue(all(shard["end"] - shard["start"] <= tile_size
                                    for shard in shards))
                self.assertTrue(torch.equal(
                    restored.read_tile(key, 0, tile_size),
                    source.read_tile(key, 0, tile_size),
                ))




    def test_streaming_reader_releases_shared_lease_when_iteration_raises(self):
        import threading

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.arange(4, dtype=torch.float32)},
                          step=1, expected_parent=None)

            def broken_reader():
                yield {
                    "key": "m", "shape": (4,), "dtype": torch.float32,
                    "numel": 4, "start": 0, "end": 2,
                    "tensor": torch.tensor([0.0, 1.0]),
                }
                raise RuntimeError("injected reader failure")

            store._iter_current_tiles_unlocked = broken_reader
            reader = store.iter_current_tiles()
            self.assertEqual(next(reader)["start"], 0)
            with self.assertRaisesRegex(RuntimeError, "injected reader failure"):
                next(reader)

            # The wrapper's finally block must release the shared flock even
            # when the underlying tile iterator raises.
            errors = []
            finished = threading.Event()

            def publish_next():
                try:
                    store.publish({"m": torch.full((4,), 7.0)},
                                  step=2, expected_parent=0)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    finished.set()

            worker = threading.Thread(target=publish_next)
            worker.start()
            worker.join(2.0)
            self.assertFalse(worker.is_alive(), "writer blocked by leaked reader lease")
            self.assertTrue(finished.is_set())
            self.assertEqual(errors, [])
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.full((4,), 7.0)))

    def test_streaming_reader_holds_shared_generation_lease_until_closed(self):
        import threading

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.arange(6, dtype=torch.float32)},
                          step=1, expected_parent=None)
            reader = store.iter_current_tiles()
            first = next(reader)
            self.assertEqual(first["start"], 0)

            started = threading.Event()
            finished = threading.Event()
            errors = []

            def publish_next():
                try:
                    started.set()
                    store.publish({"m": torch.full((6,), 9.0)},
                                  step=2, expected_parent=0)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    finished.set()

            worker = threading.Thread(target=publish_next)
            worker.start()
            self.assertTrue(started.wait(1.0))
            # The reader has not exhausted/closed its iterator, so the writer's
            # exclusive flock must not pass the shared generation-lifetime lease.
            self.assertFalse(finished.wait(0.15))
            reader.close()
            worker.join(2.0)
            self.assertFalse(worker.is_alive())
            self.assertTrue(finished.is_set())
            self.assertEqual(errors, [])
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.full((6,), 9.0)))

    def test_collect_garbage_keeps_current_and_hardlinked_payloads(self):
        from adgi.disk_generation_store import _tensor_checksum_for_disk

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            metadata = {"m": {"shape": (4,), "dtype": torch.float32, "numel": 4}}

            def records(value):
                for start in (0, 2):
                    tile = value[start:start + 2].contiguous()
                    yield {
                        "key": "m", "shape": (4,), "dtype": torch.float32,
                        "numel": 4, "start": start, "end": start + 2,
                        "tensor": tile, "sha256": _tensor_checksum_for_disk(tile),
                    }

            original = torch.arange(4, dtype=torch.float32)
            store.publish_tiles(records(original), tensor_metadata=metadata,
                                step=1, expected_parent=None)
            changed = original.clone()
            changed[2:] += 10
            store.publish_tiles(records(changed), tensor_metadata=metadata,
                                step=2, expected_parent=0)
            third = changed.clone()
            third[:2] += 20
            store.publish_tiles(records(third), tensor_metadata=metadata,
                                step=3, expected_parent=1)

            removed = store.collect_garbage(keep_latest=1)
            self.assertEqual(removed, (0, 1))
            root = Path(directory) / "generations"
            self.assertFalse((root / "gen-00000000000000000000").exists())
            self.assertFalse((root / "gen-00000000000000000001").exists())
            self.assertTrue((root / "gen-00000000000000000002").is_dir())
            restored, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 2)
            self.assertTrue(torch.equal(restored["m"], third))

    def test_collect_garbage_preserves_current_even_when_not_latest_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(3)}, step=1, expected_parent=None)
            store.publish({"m": torch.zeros(3)}, step=2, expected_parent=0)
            # Simulate a newer orphan directory; it must not displace CURRENT.
            orphan = Path(directory) / "generations" / "gen-00000000000000000002"
            orphan.mkdir()
            self.assertEqual(store.collect_garbage(keep_latest=1), (0,))
            self.assertTrue((Path(directory) / "generations" /
                             "gen-00000000000000000001").is_dir())
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.zeros(3)))

    def test_collect_garbage_waits_for_streaming_reader_lease(self):
        import threading

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(4)}, step=1, expected_parent=None)
            store.publish({"m": torch.full((4,), 2.0)}, step=2, expected_parent=0)
            reader = store.iter_current_tiles()
            self.assertEqual(next(reader)["start"], 0)

            started = threading.Event()
            finished = threading.Event()
            errors = []

            def collect():
                try:
                    started.set()
                    store.collect_garbage(keep_latest=1)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    finished.set()

            worker = threading.Thread(target=collect)
            worker.start()
            self.assertTrue(started.wait(1.0))
            self.assertFalse(finished.wait(0.15))
            reader.close()
            worker.join(2.0)
            self.assertFalse(worker.is_alive(), "collector blocked after reader closed")
            self.assertTrue(finished.is_set())
            self.assertEqual(errors, [])
            self.assertFalse((Path(directory) / "generations" /
                              "gen-00000000000000000000").exists())
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.full((4,), 2.0)))

    def test_collect_garbage_waits_for_shared_store_lock(self):
        import threading
        import time
        import fcntl

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(3)}, step=1, expected_parent=None)
            store.publish({"m": torch.zeros(3)}, step=2, expected_parent=0)
            lock_path = Path(directory) / ".publish.lock"
            started = threading.Event()
            finished = threading.Event()
            errors = []

            def collect():
                try:
                    started.set()
                    store.collect_garbage(keep_latest=1)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    finished.set()

            with lock_path.open("a+b") as reader_lock:
                fcntl.flock(reader_lock.fileno(), fcntl.LOCK_SH)
                worker = threading.Thread(target=collect)
                worker.start()
                self.assertTrue(started.wait(1.0))
                self.assertFalse(finished.wait(0.15))
                fcntl.flock(reader_lock.fileno(), fcntl.LOCK_UN)
                worker.join(2.0)
            self.assertFalse(worker.is_alive())
            self.assertTrue(finished.is_set())
            self.assertEqual(errors, [])
            self.assertFalse((Path(directory) / "generations" /
                              "gen-00000000000000000000").exists())

    def test_collect_garbage_rejects_invalid_retention_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(3)}, step=1, expected_parent=None)
            for invalid in (0, -1, True, 1.5):
                with self.subTest(value=invalid), self.assertRaises(ValueError):
                    store.collect_garbage(keep_latest=invalid)
            self.assertTrue((Path(directory) / "generations" /
                             "gen-00000000000000000000").is_dir())

    def test_collect_garbage_on_empty_store_is_noop(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            self.assertEqual(store.collect_garbage(keep_latest=2), ())


    def test_collect_garbage_partial_delete_failure_preserves_current_and_is_retryable(self):
        from unittest.mock import patch
        import adgi.disk_generation_store as generation_module

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.arange(4, dtype=torch.float32)},
                          step=1, expected_parent=None)
            store.publish({"m": torch.full((4,), 5.0)},
                          step=2, expected_parent=0)

            real_rmtree = generation_module.shutil.rmtree
            calls = []

            def fail_after_partial_removal(path, *args, **kwargs):
                calls.append(Path(path))
                victim = next((Path(path).glob("*.pt")), None)
                if victim is not None:
                    victim.unlink()
                raise OSError("injected partial generation deletion failure")

            with patch("adgi.disk_generation_store.shutil.rmtree",
                       side_effect=fail_after_partial_removal):
                with self.assertRaisesRegex(OSError, "injected partial"):
                    store.collect_garbage(keep_latest=1)

            # A partially removed obsolete generation may remain, but CURRENT
            # and its payload must remain authoritative and fully readable.
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.full((4,), 5.0)))

            # A later collection retries the leftover directory. The current
            # generation remains untouched and the operation is idempotent.
            self.assertEqual(store.collect_garbage(keep_latest=1), (0,))
            self.assertEqual(store.collect_garbage(keep_latest=1), ())
            loaded_again, manifest_again = store.load_current()
            self.assertEqual(manifest_again["generation"], 1)
            self.assertTrue(torch.equal(loaded_again["m"], torch.full((4,), 5.0)))


    def test_collect_garbage_recovers_after_forced_process_termination(self):
        import multiprocessing

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.arange(4, dtype=torch.float32)},
                          step=1, expected_parent=None)
            store.publish({"m": torch.full((4,), 5.0)},
                          step=2, expected_parent=0)

            ctx = multiprocessing.get_context("spawn")
            entered = ctx.Event()
            process = ctx.Process(
                target=_kill_gc_after_partial_generation_unlink,
                args=(directory, entered),
            )
            process.start()
            try:
                self.assertTrue(entered.wait(15), "GC did not reach partial unlink")
                process.kill()
                process.join(10)
                self.assertFalse(process.is_alive())
                self.assertNotEqual(process.exitcode, 0)

                # CURRENT's generation was not selected for deletion. A fresh
                # reader must still verify all of its payloads after the kill.
                loaded, manifest = store.load_current()
                self.assertEqual(manifest["generation"], 1)
                self.assertTrue(torch.equal(loaded["m"], torch.full((4,), 5.0)))

                # The exclusive flock is released by process death and a
                # subsequent GC can finish deleting the partial old directory.
                self.assertEqual(store.collect_garbage(keep_latest=1), (0,))
                self.assertEqual(store.collect_garbage(keep_latest=1), ())
                self.assertFalse(
                    (Path(directory) / "generations" / "gen-00000000000000000000").exists()
                )
                loaded_again, manifest_again = store.load_current()
                self.assertEqual(manifest_again["generation"], 1)
                self.assertTrue(torch.equal(loaded_again["m"], torch.full((4,), 5.0)))
            finally:
                if process.is_alive():
                    process.kill()
                    process.join(5)

    def test_collect_garbage_recovers_after_lock_holder_process_exits(self):
        import multiprocessing
        import fcntl

        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"m": torch.ones(4)}, step=1, expected_parent=None)
            store.publish({"m": torch.zeros(4)}, step=2, expected_parent=0)
            lock_path = str(Path(directory) / ".publish.lock")
            acquired = multiprocessing.Event()

            def hold_lock_then_exit(path, signal):
                with open(path, "a+b") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    signal.set()
                    # Returning closes the descriptor and the kernel releases flock.

            process = multiprocessing.Process(
                target=hold_lock_then_exit, args=(lock_path, acquired)
            )
            process.start()
            self.assertTrue(acquired.wait(2.0))
            process.join(2.0)
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode, 0)

            # A dead process must not leave a stale lease that blocks GC.
            self.assertEqual(store.collect_garbage(keep_latest=1), (0,))
            loaded, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertTrue(torch.equal(loaded["m"], torch.zeros(4)))


if __name__ == "__main__":
    unittest.main()
