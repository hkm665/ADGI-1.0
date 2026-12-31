import tempfile
import unittest

import torch

from adgi.bounded_tile_cache import BoundedTileCache
from adgi.disk_generation_store import DiskTensorGenerationStore
from adgi.disk_tile_cache_adapter import cache_tile_key, publish_cached_tiles


class DiskTileCacheAdapterTests(unittest.TestCase):
    def _make_cache(self, store):
        def load(key):
            for tile in store.iter_current_tiles():
                if cache_tile_key(tile["key"], tile["start"]) == key:
                    return tile["tensor"]
            raise KeyError(key)

        return BoundedTileCache(max_bytes=8, loader=load, writer=lambda key, value: None)

    def test_dirty_tile_overlay_publishes_one_complete_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            self.assertEqual(store.publish({"moment_m": initial}, step=1,
                                            expected_parent=None), 0)
            cache = self._make_cache(store)
            replacement = torch.tensor([20.0, 21.0])
            cache.write(cache_tile_key("moment_m", 2), replacement)
            generation = publish_cached_tiles(cache, store, step=2, expected_parent=0)
            self.assertEqual(generation, 1)
            tensors, manifest = store.load_current()
            expected = initial.clone()
            expected[2:4] = replacement
            self.assertTrue(torch.equal(tensors["moment_m"], expected))
            self.assertEqual(manifest["parent_generation"], 0)
            self.assertFalse(cache.flush_transaction(lambda _: self.fail("must be clean")))

    def test_failed_publication_keeps_current_and_dirty_cache_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            cache = self._make_cache(store)
            replacement = torch.tensor([30.0, 31.0])
            cache.write(cache_tile_key("moment_m", 0), replacement)

            def fail_before_commit(stage):
                if stage == "after_manifest":
                    raise OSError("injected generation failure")

            with self.assertRaisesRegex(OSError, "injected generation"):
                publish_cached_tiles(cache, store, step=2, expected_parent=0, stage_hook=fail_before_commit)
            tensors, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 0)
            self.assertTrue(torch.equal(tensors["moment_m"], initial))
            self.assertTrue(torch.equal(
                cache.read(cache_tile_key("moment_m", 0)), replacement
            ))

            generation = publish_cached_tiles(cache, store, step=2, expected_parent=0)
            self.assertEqual(generation, 1)
            tensors, _ = store.load_current()
            expected = initial.clone()
            expected[:2] = replacement
            self.assertTrue(torch.equal(tensors["moment_m"], expected))

    def test_evicted_dirty_tiles_are_included_in_generation_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            staged = {}

            def load(key):
                for tile in store.iter_current_tiles():
                    if cache_tile_key(tile["key"], tile["start"]) == key:
                        return tile["tensor"]
                raise KeyError(key)

            def stage(key, value):
                staged[key] = value.clone()

            cache = BoundedTileCache(max_bytes=8, loader=load, writer=stage)
            first_key = cache_tile_key("moment_m", 0)
            last_key = cache_tile_key("moment_m", 4)
            cache.write(first_key, torch.tensor([40.0, 41.0]))
            cache.write(last_key, torch.tensor([44.0]))
            self.assertIn(first_key, staged)  # dirty LRU eviction was staged
            generation = publish_cached_tiles(
                cache, store, step=2, expected_parent=0, staged_tiles=staged
            )
            self.assertEqual(generation, 1)
            self.assertEqual(staged, {})
            tensors, _ = store.load_current()
            expected = initial.clone()
            expected[0:2] = torch.tensor([40.0, 41.0])
            expected[4:5] = torch.tensor([44.0])
            self.assertTrue(torch.equal(tensors["moment_m"], expected))

    def test_post_pointer_replace_error_keeps_dirty_data_for_reconciliation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            initial = torch.arange(5, dtype=torch.float32)
            store.publish({"moment_m": initial}, step=1, expected_parent=None)
            cache = self._make_cache(store)
            replacement = torch.tensor([70.0, 71.0])
            key = cache_tile_key("moment_m", 0)
            cache.write(key, replacement)

            def fail_after_pointer_replace(stage):
                if stage == "after_current_replace":
                    raise OSError("injected post-publication error")

            with self.assertRaisesRegex(OSError, "post-publication"):
                publish_cached_tiles(
                    cache, store, step=2, expected_parent=0,
                    stage_hook=fail_after_pointer_replace,
                )
            # CURRENT already points at generation 1, but the cache correctly
            # retains its dirty tile because the publisher reported an error.
            current, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            expected = initial.clone()
            expected[:2] = replacement
            self.assertTrue(torch.equal(current["moment_m"], expected))
            self.assertTrue(torch.equal(cache.read(key), replacement))

            # Reconcile against the now-visible parent and republish the same
            # dirty value; only this successful call clears the dirty marker.
            self.assertEqual(
                publish_cached_tiles(cache, store, step=2, expected_parent=1), 2
            )
            self.assertFalse(cache.flush_transaction(lambda _: self.fail("must be clean")))

    def test_stale_cache_generation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"moment_m": torch.arange(5, dtype=torch.float32)},
                          step=1, expected_parent=None)
            cache = self._make_cache(store)
            cache.write(cache_tile_key("moment_m", 0), torch.full((2,), 9.0))
            store.publish({"moment_m": torch.full((5,), 4.0)},
                          step=2, expected_parent=0)
            with self.assertRaisesRegex(RuntimeError, "stale cache generation"):
                publish_cached_tiles(cache, store, step=3, expected_parent=0)
            _, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 1)
            self.assertEqual(cache.resident_tiles, 1)

    def test_unknown_dirty_tile_fails_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiskTensorGenerationStore(directory, tile_numel=2)
            store.publish({"moment_m": torch.arange(5, dtype=torch.float32)},
                          step=1, expected_parent=None)
            cache = self._make_cache(store)
            cache.write("not-a-real-tile", torch.ones(2))
            with self.assertRaisesRegex(ValueError, "do not match"):
                publish_cached_tiles(cache, store, step=2, expected_parent=0)
            _, manifest = store.load_current()
            self.assertEqual(manifest["generation"], 0)
            self.assertEqual(cache.resident_tiles, 1)


if __name__ == "__main__":
    unittest.main()
