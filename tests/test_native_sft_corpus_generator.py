import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_sft_data import load_semantic_sft_jsonl, split_semantic_sft_examples
from scripts.generate_native_semantic_sft_corpus import build_corpus, write_corpus


class NativeSemanticSFTCorpusGeneratorTests(unittest.TestCase):
    def test_generation_is_deterministic_and_family_disjoint(self):
        train_a, test_a, manifest_a = build_corpus(seed=29)
        train_b, test_b, manifest_b = build_corpus(seed=29)
        self.assertEqual(train_a, train_b)
        self.assertEqual(test_a, test_b)
        self.assertEqual(manifest_a, manifest_b)
        train_groups = {row["group_id"] for row in train_a}
        test_groups = {row["group_id"] for row in test_a}
        self.assertTrue(train_groups)
        self.assertTrue(test_groups)
        self.assertFalse(train_groups & test_groups)
        self.assertEqual(len({row["id"] for row in train_a + test_a}), len(train_a + test_a))
        self.assertFalse(manifest_a["benchmark_separation"]["production_benchmark_read"])
        self.assertEqual(manifest_a["label_provenance"], "synthetic_templates_not_human_annotated")

    def test_generated_train_pool_loads_and_can_be_split_by_scenario(self):
        train_pool, test_holdout, _ = build_corpus(seed=31)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train_validation_pool.jsonl"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in train_pool),
                encoding="utf-8",
            )
            examples = load_semantic_sft_jsonl(path)
        train, validation = split_semantic_sft_examples(examples, validation_fraction=0.25, seed=13)
        self.assertEqual(len(examples), len(train_pool))
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertFalse({x.group_id for x in train} & {x.group_id for x in validation})
        self.assertFalse({x.group_id for x in examples} & {x["group_id"] for x in test_holdout})

    def test_writer_emits_hash_manifest_and_separate_holdout(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = write_corpus(temp, seed=41)
            train_path = Path(temp) / "train_validation_pool.jsonl"
            test_path = Path(temp) / "test_holdout.jsonl"
            saved_manifest = json.loads((Path(temp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(train_path.is_file())
            self.assertTrue(test_path.is_file())
            self.assertEqual(saved_manifest, manifest)
            self.assertEqual(manifest["files"]["train_validation_pool.jsonl"]["count"], 24)
            self.assertEqual(manifest["files"]["test_holdout.jsonl"]["count"], 6)
            self.assertEqual(len(manifest["files"]["train_validation_pool.jsonl"]["sha256"]), 64)
            self.assertEqual(len(manifest["files"]["test_holdout.jsonl"]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
