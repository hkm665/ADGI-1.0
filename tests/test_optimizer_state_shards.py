import unittest

import torch

from adgi.optimizer_state_shards import InMemoryCPUShardStore


class InMemoryCPUShardStoreTests(unittest.TestCase):
    def test_round_trip_tiles_and_uneven_final_shard(self):
        store = InMemoryCPUShardStore(tile_size=7)
        store.initialize("layer.output", (3, 5), torch.float32)
        self.assertTrue(torch.equal(store.read_tile("layer.output", 0, 7), torch.zeros(7)))
        values = torch.arange(7, dtype=torch.float32)
        store.write_tile("layer.output", 0, 7, values)
        tail = torch.tensor([8.0], dtype=torch.float32)
        store.write_tile("layer.output", 14, 15, tail)

        restored = InMemoryCPUShardStore(tile_size=2)
        restored.load_state_dict(store.state_dict())
        self.assertEqual(restored.tile_size, 7)
        self.assertTrue(torch.equal(restored.read_tile("layer.output", 0, 7), values))
        self.assertTrue(torch.equal(restored.read_tile("layer.output", 14, 15), tail))

    def test_rejects_unknown_or_non_boundary_intervals(self):
        store = InMemoryCPUShardStore(tile_size=4)
        store.initialize("p", (9,), torch.bfloat16)
        with self.assertRaises(KeyError):
            store.read_tile("missing", 0, 4)
        with self.assertRaises(KeyError):
            store.read_tile("p", 1, 4)
        with self.assertRaises(ValueError):
            store.read_tile("p", 0, 10)

    def test_rejects_bad_write_shape_or_dtype(self):
        store = InMemoryCPUShardStore(tile_size=4)
        store.initialize("p", (6,), torch.float32)
        with self.assertRaises(ValueError):
            store.write_tile("p", 0, 4, torch.ones(3))
        with self.assertRaises(TypeError):
            store.write_tile("p", 0, 4, torch.ones(4, dtype=torch.float16))

    def test_detects_corrupt_and_missing_serialized_shards(self):
        store = InMemoryCPUShardStore(tile_size=4)
        store.initialize("p", (6,), torch.float32)
        corrupted = store.state_dict()
        corrupted["entries"]["p"]["shards"][0]["tensor"][0] = 9.0
        target = InMemoryCPUShardStore(tile_size=4)
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            target.load_state_dict(corrupted)

        missing = store.state_dict()
        missing["entries"]["p"]["shards"].pop()
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            target.load_state_dict(missing)

    def test_rejects_overlapping_or_misplaced_shard_interval(self):
        store = InMemoryCPUShardStore(tile_size=4)
        store.initialize("p", (6,), torch.float32)
        malformed = store.state_dict()
        malformed["entries"]["p"]["shards"][1]["start"] = 3
        target = InMemoryCPUShardStore(tile_size=4)
        with self.assertRaisesRegex(ValueError, "intervals"):
            target.load_state_dict(malformed)


    def test_tile_stream_round_trip_uses_bounded_tiles(self):
        source = InMemoryCPUShardStore(tile_size=4)
        source.initialize("parameter_0.exp_avg", (3, 5), torch.float32)
        source.initialize("parameter_0.exp_avg_sq", (3, 5), torch.float32)
        for key in source._entries:
            for start in range(0, 15, 4):
                end = min(start + 4, 15)
                source.write_tile(key, start, end,
                                  torch.arange(start, end, dtype=torch.float32) + len(key))
        records = list(source.iter_tiles())
        self.assertEqual(max(record["tensor"].numel() for record in records), 4)
        restored = InMemoryCPUShardStore.from_tiles(4, iter(records))
        self.assertEqual(set(restored._entries), set(source._entries))
        for key in source._entries:
            for shard in source._entries[key]["shards"]:
                start, end = shard["start"], shard["end"]
                self.assertTrue(torch.equal(source.read_tile(key, start, end),
                                            restored.read_tile(key, start, end)))

    def test_stream_restore_does_not_allocate_zero_filled_full_shards(self):
        source = InMemoryCPUShardStore(tile_size=3)
        source.initialize("m", (8,), torch.float32)
        source.write_tile("m", 0, 3, torch.tensor([1.0, 2.0, 3.0]))
        records = list(source.iter_tiles())

        original_initialize = InMemoryCPUShardStore.initialize
        def reject_initialize(*args, **kwargs):
            raise AssertionError("stream restore must not allocate zero-filled shards")
        InMemoryCPUShardStore.initialize = reject_initialize
        try:
            restored = InMemoryCPUShardStore.from_tiles(3, iter(records))
        finally:
            InMemoryCPUShardStore.initialize = original_initialize

        self.assertTrue(torch.equal(restored.read_tile("m", 0, 3),
                                    torch.tensor([1.0, 2.0, 3.0])))
        self.assertTrue(torch.equal(restored.read_tile("m", 6, 8),
                                    torch.zeros(2)))

    def test_tile_stream_restore_failure_does_not_mutate_source(self):
        source = InMemoryCPUShardStore(tile_size=3)
        source.initialize("m", (7,), torch.float32)
        records = list(source.iter_tiles())
        records[-1]["sha256"] = "0" * 64
        before = source.read_tile("m", 0, 3)
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            InMemoryCPUShardStore.from_tiles(3, iter(records))
        self.assertTrue(torch.equal(source.read_tile("m", 0, 3), before))

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            InMemoryCPUShardStore(tile_size=0)
        store = InMemoryCPUShardStore(tile_size=2)
        with self.assertRaises(TypeError):
            store.initialize("p", (3,), torch.int64)
        with self.assertRaises(ValueError):
            store.initialize("p", (0,), torch.float32)


    def test_rejects_malformed_entry_records_without_mutating_live_store(self):
        source = InMemoryCPUShardStore(tile_size=3)
        source.initialize("p", (5,), torch.float32)
        valid = source.state_dict()

        target = InMemoryCPUShardStore(tile_size=2)
        target.initialize("existing", (2,), torch.float32)
        before = target.state_dict()

        malformed_cases = []
        case = source.state_dict()
        case["entries"]["p"] = None
        malformed_cases.append(case)
        case = source.state_dict()
        case["entries"]["p"]["numel"] = 99
        malformed_cases.append(case)
        case = source.state_dict()
        case["entries"]["p"]["dtype"] = []
        malformed_cases.append(case)
        case = source.state_dict()
        case["entries"]["p"]["shards"][0] = None
        malformed_cases.append(case)
        case = source.state_dict()
        case["entries"]["p"]["shape"] = (5, True)
        malformed_cases.append(case)

        for malformed in malformed_cases:
            with self.subTest(malformed=malformed["entries"]["p"]):
                with self.assertRaises((TypeError, ValueError)):
                    target.load_state_dict(malformed)
                after = target.state_dict()
                self.assertEqual(after["tile_size"], before["tile_size"])
                self.assertEqual(after["entries"].keys(), before["entries"].keys())
                self.assertTrue(torch.equal(
                    after["entries"]["existing"]["shards"][0]["tensor"],
                    before["entries"]["existing"]["shards"][0]["tensor"],
                ))
        target.load_state_dict(valid)
        self.assertEqual(target.tile_size, 3)
        self.assertEqual(set(target._entries), {"p"})


    def test_streaming_tile_restore_round_trip_and_uneven_tail(self):
        source = InMemoryCPUShardStore(tile_size=4)
        source.initialize("layer.a", (9,), torch.float32)
        source.initialize("layer.b", (3, 2), torch.bfloat16)
        source.write_tile("layer.a", 0, 4, torch.arange(4, dtype=torch.float32))
        source.write_tile("layer.a", 4, 8, torch.arange(4, 8, dtype=torch.float32))
        source.write_tile("layer.a", 8, 9, torch.tensor([8.0]))
        source.write_tile("layer.b", 0, 4, torch.arange(4, dtype=torch.bfloat16))
        source.write_tile("layer.b", 4, 6, torch.tensor([4.0, 5.0], dtype=torch.bfloat16))

        records = []
        for key in sorted(source._entries):
            entry = source._entries[key]
            for shard in entry["shards"]:
                records.append({
                    "key": key,
                    "shape": entry["shape"],
                    "dtype": entry["dtype"],
                    "numel": entry["numel"],
                    "start": shard["start"],
                    "end": shard["end"],
                    "tensor": shard["tensor"].clone(),
                    "sha256": shard["sha256"],
                })

        restored = InMemoryCPUShardStore.from_tiles(4, iter(records))
        self.assertEqual(set(restored._entries), set(source._entries))
        for key, entry in source._entries.items():
            for shard in entry["shards"]:
                self.assertTrue(torch.equal(
                    restored.read_tile(key, shard["start"], shard["end"]),
                    shard["tensor"],
                ))

    def test_streaming_tile_restore_rejects_incomplete_or_corrupt_stream(self):
        source = InMemoryCPUShardStore(tile_size=2)
        source.initialize("p", (5,), torch.float32)
        records = []
        entry = source._entries["p"]
        for shard in entry["shards"]:
            records.append({
                "key": "p", "shape": entry["shape"], "dtype": entry["dtype"],
                "numel": entry["numel"], "start": shard["start"],
                "end": shard["end"], "tensor": shard["tensor"].clone(),
                "sha256": shard["sha256"],
            })

        with self.assertRaisesRegex(ValueError, "coverage"):
            InMemoryCPUShardStore.from_tiles(2, iter(records[:-1]))

        corrupt = [dict(record) for record in records]
        corrupt[0]["tensor"] = corrupt[0]["tensor"].clone()
        corrupt[0]["tensor"][0] = 1.0
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            InMemoryCPUShardStore.from_tiles(2, iter(corrupt))

        out_of_order = [records[1], records[0], records[2]]
        with self.assertRaises((ValueError, KeyError)):
            InMemoryCPUShardStore.from_tiles(2, iter(out_of_order))


if __name__ == "__main__":
    unittest.main()
