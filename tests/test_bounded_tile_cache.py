import unittest
import torch
from adgi.bounded_tile_cache import BoundedTileCache

class BoundedTileCacheTests(unittest.TestCase):
    def setUp(self):
        self.disk = {k: torch.arange(4, dtype=torch.float32) + i * 10
                     for i, k in enumerate(("a", "b", "c"))}
        self.fail = False
        def load(k): return self.disk[k].clone()
        def write(k, v):
            if self.fail: raise OSError("injected write failure")
            self.disk[k] = v.clone()
        self.cache = BoundedTileCache(max_bytes=32, loader=load, writer=write)

    def test_lru_dirty_eviction_and_budget(self):
        self.cache.write("a", torch.full((4,), 1.0))
        self.cache.read("b")
        self.cache.read("a")
        self.cache.read("c")
        self.assertLessEqual(self.cache.resident_bytes, 32)
        self.assertEqual(self.cache.resident_tiles, 2)
        self.cache.flush()
        self.assertTrue(torch.equal(self.disk["a"], torch.full((4,), 1.0)))

    def test_failed_eviction_retains_dirty_tile(self):
        self.cache.write("a", torch.full((4,), 7.0))
        self.cache.read("b")
        self.fail = True
        with self.assertRaisesRegex(OSError, "injected"):
            self.cache.read("c")
        self.assertEqual(self.cache.resident_bytes, 32)
        self.assertTrue(torch.equal(self.cache.read("a"), torch.full((4,), 7.0)))

    def test_reads_are_copies_and_flush_persists(self):
        value = self.cache.read("a")
        value.fill_(99)
        self.assertTrue(torch.equal(self.cache.read("a"), self.disk["a"]))
        self.cache.write("a", torch.full((4,), 3.0))
        self.cache.flush()
        self.assertTrue(torch.equal(self.disk["a"], torch.full((4,), 3.0)))

    def test_rejects_oversized_and_shape_change(self):
        with self.assertRaises(MemoryError):
            self.cache.write("huge", torch.ones(9))
        self.cache.read("a")
        with self.assertRaises(ValueError):
            self.cache.write("a", torch.ones(8))

    def test_transaction_failure_keeps_every_tile_dirty_for_retry(self):
        self.cache.write("a", torch.full((4,), 11.0))
        self.cache.write("b", torch.full((4,), 22.0))
        committed = {}
        def failed(snapshot):
            committed.update({k: v.clone() for k, v in snapshot.items()})
            raise OSError("generation publication failed")
        with self.assertRaisesRegex(OSError, "generation publication"):
            self.cache.flush_transaction(failed)
        self.assertEqual(set(committed), {"a", "b"})
        self.assertEqual(self.cache.resident_bytes, 32)
        self.assertTrue(torch.equal(self.cache.read("a"), torch.full((4,), 11.0)))
        published = {}
        def succeed(snapshot):
            published.update({k: v.clone() for k, v in snapshot.items()})
            # Mutating callback-owned payloads must not mutate cached tiles.
            for value in snapshot.values():
                value.zero_()
        self.assertTrue(self.cache.flush_transaction(succeed))
        self.assertTrue(torch.equal(published["a"], torch.full((4,), 11.0)))
        self.assertTrue(torch.equal(self.cache.read("a"), torch.full((4,), 11.0)))
        self.assertFalse(self.cache.flush_transaction(succeed))

    def test_transaction_callback_cannot_reenter_cache(self):
        self.cache.write("a", torch.ones(4))
        def reenter(snapshot):
            self.cache.write("a", torch.zeros(4))
        with self.assertRaisesRegex(RuntimeError, "inside commit callback"):
            self.cache.flush_transaction(reenter)
        self.assertTrue(torch.equal(self.cache.read("a"), torch.ones(4)))
        self.assertTrue(self.cache.flush_transaction(lambda snapshot: None))

    def test_transaction_requires_callable(self):
        with self.assertRaises(TypeError):
            self.cache.flush_transaction(None)

    def test_dirty_invalidation_requires_discard(self):
        self.cache.write("a", torch.zeros(4))
        with self.assertRaisesRegex(RuntimeError, "dirty"):
            self.cache.invalidate("a")
        self.cache.invalidate("a", discard_dirty=True)
        self.assertEqual(self.cache.resident_bytes, 0)

if __name__ == "__main__":
    unittest.main()
