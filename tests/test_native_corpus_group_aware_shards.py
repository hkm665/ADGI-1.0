import json
from pathlib import Path
import tempfile
import unittest

from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards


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


if __name__ == "__main__":
    unittest.main()
