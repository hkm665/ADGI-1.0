import json
import io
import multiprocessing
import os
import tempfile
import time
import threading
import unittest
import warnings
from contextlib import contextmanager, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
from pathlib import Path

from adgi.generation_lifecycle import collect_old_generations, exclusive_generation_lock, generation_host_identity, pin_current_generation, _lease_is_live, _write_lease_atomic
from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.benchmark_generation_gc import main as benchmark_generation_gc_main
from experiments.adgi_model_output.train_native_code_lm_streaming import _load_manifest





def _hold_generation_lease_in_child(output_dir, ready, release, result_queue):
    with pin_current_generation(output_dir) as generation:
        ready.set()
        if not release.wait(20):
            result_queue.put(("timeout", False))
            return
        result_queue.put((generation.name, (generation / "train.jsonl").is_file()))


def _wait_for_generation_lock(output_dir, acquired):
    with exclusive_generation_lock(output_dir):
        acquired.set()


def _crash_while_holding_generation_lock(output_dir, acquired):
    with exclusive_generation_lock(output_dir):
        acquired.set()
        os._exit(17)


class NativeCorpusShardPreparationTests(unittest.TestCase):
    def test_atomic_lease_write_cleans_only_owned_abandoned_temp_files(self):
        with tempfile.TemporaryDirectory() as temp:
            leases = Path(temp)
            abandoned = leases / ("." + "a" * 32 + ".tmp")
            unrelated = leases / ".abandoned.tmp"
            abandoned.write_text('{"partial":', encoding="utf-8")
            unrelated.write_text("user data", encoding="utf-8")
            _write_lease_atomic(leases, {"generation_id": "generation-test"})
            self.assertFalse(abandoned.exists())
            self.assertTrue(unrelated.is_file())
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "user data")

    def test_reader_lease_is_published_as_complete_json(self):
        with tempfile.TemporaryDirectory() as temp:
            leases = Path(temp)
            payload = {"pid": os.getpid(), "generation_id": "generation-test"}
            lease = _write_lease_atomic(leases, payload)
            self.assertEqual(json.loads(lease.read_text(encoding="utf-8")), payload)
            self.assertEqual(list(leases.glob("*.tmp")), [])

    def test_failed_lease_rename_leaves_no_visible_json_lease(self):
        with tempfile.TemporaryDirectory() as temp:
            leases = Path(temp)
            with mock.patch(
                "adgi.generation_lifecycle.os.replace",
                side_effect=OSError("simulated atomic rename failure"),
            ):
                with self.assertRaises(OSError):
                    _write_lease_atomic(leases, {"generation_id": "generation-test"})
            self.assertEqual(list(leases.glob("*.json")), [])
            self.assertEqual(list(leases.glob("*.tmp")), [])

    def test_interrupted_lease_write_leaves_no_visible_json_lease(self):
        with tempfile.TemporaryDirectory() as temp:
            leases = Path(temp)
            with mock.patch(
                "adgi.generation_lifecycle.json.dump",
                side_effect=OSError("simulated interrupted write"),
            ):
                with self.assertRaises(OSError):
                    _write_lease_atomic(leases, {"generation_id": "generation-test"})
            self.assertEqual(list(leases.glob("*.json")), [])
            self.assertEqual(list(leases.glob("*.tmp")), [])

    def test_streaming_shards_are_deterministic_and_keep_duplicates_together(self):
        rows = [{"document_id": f"d{i}", "text": f"unique document content {i}"} for i in range(120)]
        rows += [{"document_id": "duplicate", "text": "  " + rows[0]["text"] + "  "}]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, root / "out1")
            second = prepare_shards(source, root / "out2")
            self.assertEqual(first["shard_sha256"], second["shard_sha256"])
            locations = {}
            for split in ("train", "validation", "test"):
                shard = root / "out1" / f"{split}.jsonl"
                for line in shard.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    locations[row["document_id"]] = split
            self.assertEqual(locations["d0"], locations["duplicate"])
            self.assertEqual(len(locations), len(rows))
            self.assertTrue(all(first["document_counts"][key] > 0 for key in ("train", "validation", "test")))
            self.assertTrue((root / "out1" / "manifest.json").is_file())
            self.assertEqual(json.loads((root / "out1" / "manifest.json").read_text(encoding="utf-8"))["schema"], "adgi-native-corpus-shards-v4")
            self.assertEqual(_load_manifest(root / "out1")["schema"], "adgi-native-corpus-shards-v4")
            generation_id = (root / "out1" / "CURRENT").read_text(encoding="utf-8").strip()
            generation_dir = root / "out1" / "generations" / generation_id
            self.assertTrue(generation_dir.is_dir())
            self.assertEqual(json.loads((generation_dir / "manifest.json").read_text(encoding="utf-8"))["generation_id"], generation_id)
            for split in ("train", "validation", "test"):
                self.assertEqual((generation_dir / f"{split}.jsonl").read_bytes(), (root / "out1" / f"{split}.jsonl").read_bytes())

    def test_manifest_binds_original_corpus_bytes(self):
        rows = [{"document_id": f"source-{i}", "text": f"source identity text {i}"} for i in range(120)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source_bytes = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
            source.write_bytes(source_bytes)
            manifest = prepare_shards(source, root / "out")
            self.assertEqual(manifest["source_corpus_sha256"], __import__("hashlib").sha256(source_bytes).hexdigest())
            self.assertEqual(manifest["source_corpus_bytes"], len(source_bytes))
            generation = root / "out" / "generations" / manifest["generation_id"]
            stored = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["source_corpus_sha256"], manifest["source_corpus_sha256"])
            self.assertEqual(stored["source_corpus_bytes"], len(source_bytes))

    def test_rejects_source_corpus_changed_during_second_pass(self):
        rows = [{"document_id": f"mutation-{i}", "text": f"mutation guard text {i}"} for i in range(120)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            import experiments.adgi_model_output.prepare_native_corpus_shards as shard_module
            original_iter = shard_module._iter_records
            calls = {"count": 0}

            def mutate_after_second_pass(path, *, chunk_size, include_provenance=False):
                calls["count"] += 1
                yield from original_iter(path, chunk_size=chunk_size, include_provenance=include_provenance)
                if calls["count"] == 2:
                    source.write_text("source changed after shard emission\n", encoding="utf-8")

            with mock.patch.object(shard_module, "_iter_records", side_effect=mutate_after_second_pass):
                with self.assertRaisesRegex(RuntimeError, "source corpus changed during shard preparation"):
                    prepare_shards(source, root / "out")
            self.assertFalse((root / "out" / "CURRENT").exists())

    def test_streaming_loader_rejects_invalid_v4_source_corpus_identity(self):
        rows = [{"document_id": f"bad-source-{i}", "text": f"bad source identity text {i}"} for i in range(120)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            prepare_shards(source, root / "out")
            current = (root / "out" / "CURRENT").read_text(encoding="utf-8").strip()
            generation = root / "out" / "generations" / current
            manifest_path = generation / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["source_corpus_sha256"] = "invalid"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source corpus SHA-256 is invalid"):
                _load_manifest(root / "out")

    def test_current_pointer_rejects_path_traversal_and_missing_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "generations").mkdir()
            (root / "CURRENT").write_text("../outside" + chr(10), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid corpus CURRENT"):
                _load_manifest(root)
            (root / "CURRENT").write_text("generation-missing" + chr(10), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "missing corpus generation"):
                _load_manifest(root)

    def test_current_and_generations_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target"
            target.write_text("generation-escape" + chr(10), encoding="utf-8")
            (root / "CURRENT").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "CURRENT pointer must not be a symbolic link"):
                _load_manifest(root)
            (root / "CURRENT").unlink()
            outside = root / "outside"
            outside.mkdir()
            (root / "generations").symlink_to(outside, target_is_directory=True)
            (root / "CURRENT").write_text("generation-safe" + chr(10), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "generations directory is missing or unsafe"):
                _load_manifest(root)

    def test_failed_preparation_keeps_previous_generation_active(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            rows = [{"document_id": f"good-{i}", "text": f"unique safe content {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            output = root / "out"
            prepare_shards(source, output)
            previous = (output / "CURRENT").read_text(encoding="utf-8")
            previous_generation = output / "generations" / previous.strip()
            source.write_text("{ malformed json" + chr(10), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_shards(source, output)
            self.assertEqual((output / "CURRENT").read_text(encoding="utf-8"), previous)
            self.assertTrue(previous_generation.is_dir())

    def test_ambiguous_published_generation_is_retained_if_current_advances(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            rows = [{"document_id": f"advance-{i}", "text": f"advance pointer test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            output = root / "out"
            real_replace = os.replace
            advanced_id = "generation-" + ("a" * 32)

            def replace_current_then_advance(src, dst):
                result = real_replace(src, dst)
                if Path(dst).name == "CURRENT":
                    advanced_dir = output / "generations" / advanced_id
                    advanced_dir.mkdir()
                    (advanced_dir / "manifest.json").write_text(
                        json.dumps({"generation_id": advanced_id}), encoding="utf-8"
                    )
                    pointer = output / ".external-current.tmp"
                    pointer.write_text(advanced_id + chr(10), encoding="utf-8")
                    real_replace(pointer, output / "CURRENT")
                    raise OSError("injected failure after a competing CURRENT advance")
                return result

            with mock.patch(
                "experiments.adgi_model_output.prepare_native_corpus_shards.os.replace",
                side_effect=replace_current_then_advance,
            ):
                with self.assertRaisesRegex(OSError, "competing CURRENT advance"):
                    prepare_shards(source, output)

            current_id = (output / "CURRENT").read_text(encoding="utf-8").strip()
            self.assertEqual(current_id, advanced_id)
            published_candidates = [
                path for path in (output / "generations").glob("generation-*")
                if path.name != advanced_id
            ]
            self.assertEqual(len(published_candidates), 1)
            self.assertTrue((published_candidates[0] / "manifest.json").is_file())

            # The ambiguous generation is not leaked permanently: lease-aware
            # GC can reclaim it once it is neither current nor leased.
            orphan_name = published_candidates[0].name
            gc_result = collect_old_generations(output, keep_last=1)
            self.assertIn(orphan_name, gc_result["removed"])
            self.assertFalse((output / "generations" / orphan_name).exists())

    def test_post_replace_exception_never_deletes_current_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            rows = [{"document_id": f"after-{i}", "text": f"post replace failure text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            output = root / "out"
            real_replace = os.replace

            def replace_current_then_raise(src, dst):
                result = real_replace(src, dst)
                if Path(dst).name == "CURRENT":
                    raise OSError("injected failure after CURRENT replacement")
                return result

            with mock.patch(
                "experiments.adgi_model_output.prepare_native_corpus_shards.os.replace",
                side_effect=replace_current_then_raise,
            ):
                with self.assertRaisesRegex(OSError, "after CURRENT replacement"):
                    prepare_shards(source, output)

            current_id = (output / "CURRENT").read_text(encoding="utf-8").strip()
            current_generation = output / "generations" / current_id
            self.assertTrue(current_generation.is_dir())
            manifest = json.loads((current_generation / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["generation_id"], current_id)

    def test_failed_current_pointer_replace_keeps_previous_generation_active(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            rows = [{"document_id": f"stable-{i}", "text": f"stable unique text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            output = root / "out"
            prepare_shards(source, output)
            previous = (output / "CURRENT").read_text(encoding="utf-8")
            real_replace = __import__("os").replace
            def fail_current_replace(src, dst):
                if Path(dst).name == "CURRENT":
                    raise OSError("injected CURRENT publication failure")
                return real_replace(src, dst)
            with mock.patch("experiments.adgi_model_output.prepare_native_corpus_shards.os.replace", side_effect=fail_current_replace):
                with self.assertRaisesRegex(OSError, "injected CURRENT"):
                    prepare_shards(source, output)
            self.assertEqual((output / "CURRENT").read_text(encoding="utf-8"), previous)
            previous_generation = output / "generations" / previous.strip()
            self.assertTrue(previous_generation.is_dir())
            generations = list((output / "generations").glob("generation-*"))
            self.assertEqual([path.name for path in generations], [previous.strip()])
            previous_manifest = json.loads((previous_generation / "manifest.json").read_text(encoding="utf-8"))
            mirror_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mirror_manifest["generation_id"], previous_manifest["generation_id"])
            for split in ("train", "validation", "test"):
                self.assertEqual(
                    (output / f"{split}.jsonl").read_bytes(),
                    (previous_generation / f"{split}.jsonl").read_bytes(),
                )

    def test_mirror_refresh_failure_keeps_canonical_generation_active(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"old-{i}", "text": f"old unique corpus text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            previous = prepare_shards(source, output)
            rows = [{"document_id": f"new-{i}", "text": f"new unique corpus text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            with mock.patch("experiments.adgi_model_output.prepare_native_corpus_shards.shutil.copyfile", side_effect=OSError("injected mirror failure")):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    published = prepare_shards(source, output)
            current = (output / "CURRENT").read_text(encoding="utf-8").strip()
            self.assertNotEqual(current, previous["generation_id"])
            self.assertEqual(published["generation_id"], current)
            self.assertEqual(_load_manifest(output)["generation_id"], current)
            self.assertTrue(any("compatibility mirrors could not be fully refreshed" in str(item.message) for item in caught))

    def test_concurrent_publishers_leave_current_pointing_to_one_complete_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            rows = [{"document_id": f"parallel-{i}", "text": f"parallel unique corpus text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
            output = root / "out"
            barrier = threading.Barrier(2)
            import experiments.adgi_model_output.prepare_native_corpus_shards as shard_module
            real_lock = shard_module.exclusive_generation_lock
            @contextmanager
            def synchronized_lock(output_dir):
                barrier.wait(timeout=30)
                with real_lock(output_dir):
                    yield
            with mock.patch("experiments.adgi_model_output.prepare_native_corpus_shards.exclusive_generation_lock", side_effect=synchronized_lock):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(prepare_shards, source, output) for _ in range(2)]
                    results = [future.result(timeout=120) for future in futures]
            generation_id = (output / "CURRENT").read_text(encoding="utf-8").strip()
            generation_dir = output / "generations" / generation_id
            manifest = _load_manifest(generation_dir)
            self.assertEqual(manifest["generation_id"], generation_id)
            self.assertIn(manifest["shard_sha256"], [result["shard_sha256"] for result in results])
            mirror_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mirror_manifest["generation_id"], generation_id)
            for split in ("train", "validation", "test"):
                self.assertEqual(
                    (output / f"{split}.jsonl").read_bytes(),
                    (generation_dir / f"{split}.jsonl").read_bytes(),
                )

    def test_generation_gc_preserves_active_reader_lease_then_collects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"a-{i}", "text": f"first generation text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, output)
            with pin_current_generation(output) as pinned:
                self.assertEqual(pinned.name, first["generation_id"])
                rows = [{"document_id": f"b-{i}", "text": f"second generation text {i}"} for i in range(120)]
                source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                second = prepare_shards(source, output)
                result = collect_old_generations(output, keep_last=1)
                self.assertIn(first["generation_id"], result["retained"])
                self.assertTrue(pinned.is_dir())
                self.assertTrue((pinned / "train.jsonl").is_file())
                self.assertEqual((output / "CURRENT").read_text(encoding="utf-8").strip(), second["generation_id"])
            result = collect_old_generations(output, keep_last=1)
            self.assertIn(first["generation_id"], result["removed"])
            self.assertFalse((output / "generations" / first["generation_id"]).exists())
            self.assertTrue((output / "generations" / second["generation_id"]).is_dir())

    def test_cross_process_reader_lease_blocks_generation_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"a-{i}", "text": f"cross process first corpus {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, output)

            context = multiprocessing.get_context("spawn")
            ready = context.Event()
            release = context.Event()
            result_queue = context.Queue()
            reader = context.Process(
                target=_hold_generation_lease_in_child,
                args=(str(output), ready, release, result_queue),
            )
            reader.start()
            try:
                self.assertTrue(ready.wait(15), "child reader did not acquire its lease")
                rows = [{"document_id": f"b-{i}", "text": f"cross process second corpus {i}"} for i in range(120)]
                source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                second = prepare_shards(source, output)
                result = collect_old_generations(output, keep_last=1)
                self.assertIn(first["generation_id"], result["retained"])
                self.assertTrue((output / "generations" / first["generation_id"]).is_dir())
                self.assertTrue((output / "generations" / first["generation_id"] / "train.jsonl").is_file())
                self.assertEqual((output / "CURRENT").read_text(encoding="utf-8").strip(), second["generation_id"])
                release.set()
                reader.join(15)
                self.assertEqual(reader.exitcode, 0)
                self.assertEqual(result_queue.get(timeout=3), (first["generation_id"], True))
                result = collect_old_generations(output, keep_last=1)
                self.assertIn(first["generation_id"], result["removed"])
                self.assertFalse((output / "generations" / first["generation_id"]).exists())
            finally:
                release.set()
                if reader.is_alive():
                    reader.terminate()
                    reader.join(5)
                result_queue.close()
                result_queue.join_thread()

    def test_generation_gc_keeps_non_object_json_lease_conservatively(self):
        with tempfile.TemporaryDirectory() as temp:
            for index, content in enumerate(("null", "[]", '"not-a-lease"', "17")):
                lease = Path(temp) / f"malformed-{index}.json"
                lease.write_text(content, encoding="utf-8")
                self.assertTrue(_lease_is_live(lease, "generation-test"))
                self.assertTrue(lease.exists())

    def test_generation_gc_keeps_unverifiable_lease_conservatively(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"a-{i}", "text": f"lease test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, output)
            generation = output / "generations" / first["generation_id"]
            lease_dir = generation / ".leases"
            lease_dir.mkdir()
            (lease_dir / "unknown.json").write_text(json.dumps({"pid": 99999999, "host_identity": "another-host|different-boot|different-pid-namespace", "generation_id": first["generation_id"]}), encoding="utf-8")
            rows = [{"document_id": f"b-{i}", "text": f"new lease test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            second = prepare_shards(source, output)
            result = collect_old_generations(output, keep_last=1)
            self.assertIn(first["generation_id"], result["retained"])
            self.assertTrue(generation.is_dir())
            self.assertTrue((output / "generations" / second["generation_id"]).is_dir())

    def test_generation_gc_retains_generation_with_dangling_lease_dir_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"a-{i}", "text": f"symlink lease test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, output)
            generation = output / "generations" / first["generation_id"]
            (generation / ".leases").symlink_to(root / "missing-leases", target_is_directory=True)
            rows = [{"document_id": f"b-{i}", "text": f"new symlink lease test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            second = prepare_shards(source, output)
            result = collect_old_generations(output, keep_last=1)
            self.assertIn(first["generation_id"], result["retained"])
            self.assertTrue(generation.is_dir())
            self.assertTrue((output / "generations" / second["generation_id"]).is_dir())

    def test_gc_cannot_remove_generation_between_rename_and_current_switch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"old-{i}", "text": f"old generation race text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, output)
            previous_generation = output / "generations" / first["generation_id"]

            rows = [{"document_id": f"new-{i}", "text": f"new generation race text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            import experiments.adgi_model_output.prepare_native_corpus_shards as shard_module
            real_replace = shard_module.os.replace
            renamed = threading.Event()
            allow_pointer = threading.Event()
            gc_finished = threading.Event()

            def pause_after_generation_rename(src, dst):
                result = real_replace(src, dst)
                if Path(dst).name.startswith("generation-"):
                    renamed.set()
                    if not allow_pointer.wait(15):
                        raise TimeoutError("test did not release publisher after generation rename")
                return result

            with mock.patch("experiments.adgi_model_output.prepare_native_corpus_shards.os.replace", side_effect=pause_after_generation_rename):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    publisher = pool.submit(prepare_shards, source, output)
                    self.assertTrue(renamed.wait(15), "publisher did not reach immutable generation rename")
                    future_ns = time.time_ns() + 60_000_000_000
                    os.utime(previous_generation, ns=(future_ns, future_ns))
                    collector = pool.submit(
                        lambda: (collect_old_generations(output, keep_last=1), gc_finished.set())
                    )
                    self.assertFalse(gc_finished.wait(0.2), "collector bypassed publisher lifecycle lock")
                    allow_pointer.set()
                    published = publisher.result(timeout=30)
                    result, _ = collector.result(timeout=30)

            current = (output / "CURRENT").read_text(encoding="utf-8").strip()
            self.assertEqual(current, published["generation_id"])
            self.assertIn(current, result["retained"])
            self.assertTrue((output / "generations" / current).is_dir())

    def test_generation_gc_benchmark_cli_reports_scan_metrics(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = benchmark_generation_gc_main(["--generations", "8", "--leases-per-generation", "2"])
        self.assertEqual(status, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["generations_scanned"], 8)
        self.assertEqual(report["lease_records_created"], 16)
        self.assertEqual(report["retained"], 8)
        self.assertEqual(report["removed"], 0)
        self.assertGreaterEqual(report["elapsed_seconds"], 0)

    def test_generation_gc_scans_many_generations_and_retains_unknown_leases(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            generations = output / "generations"
            generations.mkdir()
            names = []
            for index in range(128):
                name = f"generation-{index:08d}"
                generation = generations / name
                lease_dir = generation / ".leases"
                lease_dir.mkdir(parents=True)
                for lease_index in range(2):
                    payload = {
                        "pid": 100000 + lease_index,
                        "host_identity": "remote-host|remote-boot|remote-pid-namespace",
                        "generation_id": name,
                    }
                    (lease_dir / f"{lease_index}.json").write_text(json.dumps(payload), encoding="utf-8")
                names.append(name)
            (output / "CURRENT").write_text(names[-1] + "\n", encoding="utf-8")
            result = collect_old_generations(output, keep_last=1)
            self.assertEqual(result["current"], names[-1])
            self.assertEqual(set(result["retained"]), set(names))
            self.assertEqual(result["removed"], [])

    def test_generation_gc_reclaims_provably_dead_local_lease(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"a-{i}", "text": f"dead lease test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            first = prepare_shards(source, output)
            generation = output / "generations" / first["generation_id"]
            lease_dir = generation / ".leases"
            lease_dir.mkdir()
            lease = lease_dir / "dead.json"
            lease.write_text(json.dumps({
                "pid": 987654321,
                "host_identity": generation_host_identity(),
                "process_start_identity": "proc-start:1",
                "generation_id": first["generation_id"],
            }), encoding="utf-8")
            rows = [{"document_id": f"b-{i}", "text": f"new dead lease test text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            second = prepare_shards(source, output)
            with mock.patch("adgi.generation_lifecycle.os.kill", side_effect=ProcessLookupError):
                result = collect_old_generations(output, keep_last=1)
            self.assertIn(first["generation_id"], result["removed"])
            self.assertFalse(lease.exists())
            self.assertTrue((output / "generations" / second["generation_id"]).is_dir())

    def test_generation_gc_reclaims_lease_when_pid_was_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            lease = Path(temp) / "reused.json"
            lease.write_text(json.dumps({
                "pid": 4321,
                "host_identity": generation_host_identity(),
                "process_start_identity": "old-process-incarnation",
                "generation_id": "generation-test",
            }), encoding="utf-8")
            with mock.patch("adgi.generation_lifecycle.os.kill"), mock.patch(
                "adgi.generation_lifecycle._process_start_identity",
                return_value="new-process-incarnation",
            ):
                self.assertFalse(_lease_is_live(lease, "generation-test"))
            self.assertFalse(lease.exists())

    def test_generation_gc_keeps_legacy_lease_without_process_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            lease = Path(temp) / "legacy.json"
            lease.write_text(json.dumps({
                "pid": 4321,
                "host_identity": generation_host_identity(),
                "generation_id": "generation-test",
            }), encoding="utf-8")
            with mock.patch("adgi.generation_lifecycle.os.kill"):
                self.assertTrue(_lease_is_live(lease, "generation-test"))
            self.assertTrue(lease.exists())

    def test_raw_json_metadata_is_preserved_in_emitted_shards(self):
        rows = [
            {"document_id": f"raw-{i}", "text": f"distinct raw text {i}", "metadata": {
                "nested": [i, {"unicode": "café ☕", "escaped": "line\nnext"}],
                "flag": True,
            }}
            for i in range(120)
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source_bytes = "".join(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\r\n"
                for row in rows
            ).encode("utf-8")
            source.write_bytes(source_bytes)
            prepare_shards(source, root / "out")
            emitted = {}
            for split in ("train", "validation", "test"):
                for line in (root / "out" / f"{split}.jsonl").read_bytes().splitlines():
                    row = json.loads(line)
                    emitted[row["document_id"]] = line
            expected = {
                row["document_id"]: json.dumps(
                    row, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                for row in rows
            }
            self.assertEqual(emitted, expected)

    def test_group_aware_digest_collisions_do_not_merge_distinct_content(self):
        import experiments.adgi_model_output.prepare_native_corpus_shards as shard_module
        from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards

        rows = [
            {"document_id": f"collision-{i:04d}", "text": f"distinct-content-{i:04d}"}
            for i in range(120)
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source.write_text(
                "".join(json.dumps(row, separators=(",", ":")) + "\\n" for row in rows),
                encoding="utf-8",
            )
            original_iter = shard_module._iter_records

            def colliding_iter(*args, **kwargs):
                for record in original_iter(*args, **kwargs):
                    values = list(record)
                    values[2] = "0" * 64
                    yield tuple(values)

            with mock.patch.object(shard_module, "_iter_records", side_effect=colliding_iter):
                result = prepare_shards(source, root / "out", split_strategy="group_aware")

            manifest = json.loads(
                (root / "out" / "generations" / result["generation_id"] / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["split"]["component_count"], len(rows))
            self.assertEqual(manifest["unique_normalized_content_groups"], len(rows))

            # Replay uses the original source-derived digest and independently verifies
            # that every distinct normalized body remains a separate component.
            replay = verify_source_to_shards(source, root / "out")
            self.assertEqual(replay["component_count"], len(rows))
            self.assertTrue(replay["verified"])


    def test_rejects_duplicate_ids_and_empty_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source.write_text(
                json.dumps({"document_id": "x", "text": "one"}) + "\n" +
                json.dumps({"document_id": "x", "text": "two"}) + "\n" +
                json.dumps({"document_id": "z", "text": "three"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate document_id"):
                prepare_shards(source, root / "out")
            source.write_text("".join(
                json.dumps({"document_id": f"x{i}", "text": f"one unique {i}"}) + "\n"
                for i in range(3)
            ), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "did not populate"):
                prepare_shards(source, root / "out", train_fraction=0.999, validation_fraction=0.0005)

    def test_rejects_normalized_duplicate_only_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            source.write_text("".join(
                json.dumps({"document_id": f"x{i}", "text": "same  text"}) + "\n"
                for i in range(4)
            ), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "three distinct"):
                prepare_shards(source, root / "out")


    def test_gc_retention_order_is_not_changed_by_reading_an_old_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "corpus.jsonl"
            output = root / "out"
            rows = [{"document_id": f"old-{i}", "text": f"old retention text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            old = prepare_shards(source, output)
            old_dir = output / "generations" / old["generation_id"]

            # A reader touching an old generation changes its directory mtime.
            with pin_current_generation(output):
                pass
            future_ns = time.time_ns() + 120_000_000_000
            os.utime(old_dir, ns=(future_ns, future_ns))

            rows = [{"document_id": f"new-{i}", "text": f"new retention text {i}"} for i in range(120)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            new = prepare_shards(source, output)

            result = collect_old_generations(output, keep_last=1)
            self.assertIn(new["generation_id"], result["retained"])
            self.assertIn(old["generation_id"], result["removed"])
            self.assertFalse(old_dir.exists())


    def test_generation_lock_uses_one_stable_lock_byte(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with exclusive_generation_lock(root):
                lock_path = root / ".publish.lock"
                self.assertTrue(lock_path.is_file())
                self.assertEqual(lock_path.stat().st_size, 1)
            self.assertEqual(lock_path.stat().st_size, 1)

    def test_generation_lock_serializes_processes_and_recovers_after_crash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            acquired = multiprocessing.Event()
            child = multiprocessing.Process(target=_wait_for_generation_lock, args=(root, acquired))
            with exclusive_generation_lock(root):
                child.start()
                self.assertFalse(acquired.wait(0.3), "child acquired lock while parent still held it")
            self.assertTrue(acquired.wait(5), "child did not acquire released lock")
            child.join(5)
            self.assertEqual(child.exitcode, 0)

            crashed = multiprocessing.Event()
            child = multiprocessing.Process(target=_crash_while_holding_generation_lock, args=(root, crashed))
            child.start()
            self.assertTrue(crashed.wait(5), "child never acquired lock before crash")
            child.join(5)
            self.assertEqual(child.exitcode, 17)
            with exclusive_generation_lock(root):
                self.assertTrue((root / ".publish.lock").is_file())


if __name__ == "__main__":
    unittest.main()
