import json
from pathlib import Path
import tempfile
import unittest

from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards
from experiments.adgi_model_output.audit_native_corpus_source_provenance import audit_source_provenance_leakage


class NativeCorpusGroupAwareShardTests(unittest.TestCase):
    def _read_partition(self, generation, name):
        return [
            json.loads(line)["document_id"]
            for line in (generation / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]

    def test_v5_keeps_provenance_families_and_exact_duplicates_together(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = []
            for index in range(600):
                rows.append({
                    "document_id": f"doc-{index:04d}",
                    "text": f"unique natural language record {index}",
                    "document_family_id": f"family-{index // 2:04d}",
                })
            # Exercise the other namespaced identities without bridging the full corpus.
            rows.extend([
                {"document_id": "source-A", "text": "source identity A", "source_document_id": "same-source"},
                {"document_id": "source-B", "text": "source identity B", "source_document_id": "same-source"},
                {"document_id": "url-A", "text": "URL identity A", "canonical_url": "https://example.test/same"},
                {"document_id": "url-B", "text": "URL identity B", "canonical_url": "https://example.test/same"},
            ])
            # Exact normalized duplicate with distinct provenance joins both identity graphs.
            rows.extend([
                {"document_id": "duplicate-A", "text": "same exact body", "document_family_id": "bridge-A"},
                {"document_id": "duplicate-B", "text": "same   exact body", "canonical_url": "https://example.test/bridge"},
                {"document_id": "duplicate-C", "text": "third body", "document_family_id": "bridge-A",
                 "canonical_url": "https://example.test/bridge"},
            ])
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "shards"
            manifest = prepare_shards(
                source, output, train_fraction=0.7, validation_fraction=0.15,
                split_strategy="group_aware",
            )
            self.assertEqual(manifest["schema"], "adgi-native-corpus-shards-v5")
            self.assertEqual(manifest["split"]["algorithm"], "connected-components-v1")
            self.assertEqual(manifest["split"]["identity_fields"], [
                "source_document_id", "document_family_id", "canonical_url"
            ])
            generation = output / "generations" / manifest["generation_id"]
            partition_of = {}
            for name in ("train", "validation", "test"):
                for document_id in self._read_partition(generation, name):
                    self.assertNotIn(document_id, partition_of)
                    partition_of[document_id] = name
            self.assertEqual(len(partition_of), len(rows))
            for index in range(0, 600, 2):
                self.assertEqual(partition_of[f"doc-{index:04d}"], partition_of[f"doc-{index + 1:04d}"])
            self.assertEqual(partition_of["duplicate-A"], partition_of["duplicate-B"])
            self.assertEqual(partition_of["duplicate-A"], partition_of["duplicate-C"])
            self.assertGreater(manifest["split"]["component_count"], 0)
            self.assertEqual(partition_of["source-A"], partition_of["source-B"])
            self.assertEqual(partition_of["url-A"], partition_of["url-B"])
            self.assertEqual(sum(manifest["document_counts"].values()), len(rows))
            replay = verify_source_to_shards(source, output)
            self.assertTrue(replay["valid"])
            self.assertTrue(replay["group_aware_verified"])
            self.assertEqual(replay["component_count"], manifest["split"]["component_count"])
            self.assertEqual(replay["document_counts"], manifest["document_counts"])
            audit = audit_source_provenance_leakage(output)
            self.assertTrue(audit["valid"])
            self.assertEqual(audit["cross_split_identity_group_count"], 0)


    def test_v5_replay_rejects_provenance_tampering_even_after_manifest_digest_update(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = [
                {"document_id": f"record-{index:04d}", "text": f"body {index}",
                 "document_family_id": f"family-{index // 2:04d}"}
                for index in range(600)
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "shards"
            manifest = prepare_shards(
                source, output, train_fraction=0.7, validation_fraction=0.15,
                split_strategy="group_aware",
            )
            generation = output / "generations" / manifest["generation_id"]
            sidecar = generation / "source_provenance.jsonl"
            sidecar_rows = sidecar.read_text(encoding="utf-8").splitlines()
            forged = json.loads(sidecar_rows[0])
            forged["document_family_id"] = "forged-family"
            sidecar_rows[0] = json.dumps(forged, ensure_ascii=False, separators=(",", ":"))
            sidecar.write_text("\n".join(sidecar_rows) + "\n", encoding="utf-8")
            manifest_path = generation / "manifest.json"
            changed = json.loads(manifest_path.read_text(encoding="utf-8"))
            import hashlib
            changed["source_provenance"]["sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source provenance sidecar differs from source corpus metadata"):
                verify_source_to_shards(source, output)

    def test_v5_replay_rejects_shard_tampering_even_after_manifest_digest_update(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = [
                {"document_id": f"record-{index:04d}", "text": f"body {index}"}
                for index in range(600)
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "shards"
            manifest = prepare_shards(
                source, output, train_fraction=0.7, validation_fraction=0.15,
                split_strategy="group_aware",
            )
            generation = output / "generations" / manifest["generation_id"]
            shard = generation / "train.jsonl"
            shard.write_bytes(shard.read_bytes().replace(b"body", b"evil", 1))
            manifest_path = generation / "manifest.json"
            changed = json.loads(manifest_path.read_text(encoding="utf-8"))
            import hashlib
            changed["shard_sha256"]["train"] = hashlib.sha256(shard.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shard content or group-aware split membership"):
                verify_source_to_shards(source, output)

    def test_v4_default_remains_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = [
                {"document_id": f"legacy-{index}", "text": f"legacy body {index}"}
                for index in range(120)
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            manifest = prepare_shards(source, root / "shards")
            self.assertEqual(manifest["schema"], "adgi-native-corpus-shards-v4")


    def test_v5_residual_allocator_is_disk_backed_byte_aware_and_independently_replayed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = []
            for index in range(900):
                family = index // 3
                payload = ("x" * (20 + (index % 17) * 13))
                rows.append({
                    "document_id": f"residual-{index:04d}",
                    "text": f"family {family} record {index} {payload}",
                    "document_family_id": f"residual-family-{family:04d}",
                })
            source_bytes = "".join(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in rows
            ).encode("utf-8")
            source.write_bytes(source_bytes)
            output = root / "residual-shards"
            manifest = prepare_shards(
                source, output, train_fraction=0.8, validation_fraction=0.1,
                split_strategy="group_aware_residual", byte_balance_weight=0.65,
            )
            split = manifest["split"]
            self.assertEqual(manifest["schema"], "adgi-native-corpus-shards-v5")
            self.assertEqual(split["algorithm"], "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement")
            self.assertGreaterEqual(split["residual_allocation"]["refinement_passes"], 1)
            self.assertGreaterEqual(split["residual_allocation"]["pairwise_refinement_passes"], 1)
            self.assertEqual(split["residual_allocation"]["byte_balance_weight"], 0.65)
            self.assertEqual(split["residual_allocation"]["component_count"], 300)
            generation = output / "generations" / manifest["generation_id"]
            locations = {}
            byte_totals = {"train": 0, "validation": 0, "test": 0}
            for name in ("train", "validation", "test"):
                for line in (generation / f"{name}.jsonl").read_bytes().splitlines(keepends=True):
                    row = json.loads(line)
                    locations[row["document_id"]] = name
                    byte_totals[name] += len(line)
            for family in range(300):
                members = [locations[f"residual-{index:04d}"] for index in range(family * 3, family * 3 + 3)]
                self.assertEqual(len(set(members)), 1)
            self.assertEqual(byte_totals, split["residual_allocation"]["byte_actual"])
            self.assertEqual(sum(manifest["document_counts"].values()), len(rows))
            replay = verify_source_to_shards(source, output)
            self.assertTrue(replay["valid"])
            self.assertTrue(replay["group_aware_verified"])
            self.assertTrue(replay["residual_allocation_verified"])
            self.assertEqual(replay["document_counts"], manifest["document_counts"])


if __name__ == "__main__":
    unittest.main()
