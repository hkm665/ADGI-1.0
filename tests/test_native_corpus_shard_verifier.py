import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import experiments.adgi_model_output.prepare_native_corpus_shards as shard_preparer
import experiments.adgi_model_output.train_native_code_lm_streaming as streaming_trainer
from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
import experiments.adgi_model_output.verify_native_corpus_shards as shard_verifier
from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards


class NativeCorpusShardVerifierTests(unittest.TestCase):
    def _prepare(self, root):
        source = root / "source.jsonl"
        rows = [
            {"document_id": f"verify-{index}", "text": f"source to shard proof {index}"}
            for index in range(120)
        ]
        source_bytes = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
        source.write_bytes(source_bytes)
        output = root / "shards"
        manifest = prepare_shards(source, output)
        return source, output, manifest, source_bytes

    def test_verifies_exact_source_to_shard_membership(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, manifest, source_bytes = self._prepare(Path(temp))
            result = verify_source_to_shards(source, output)
            self.assertTrue(result["valid"])
            self.assertEqual(result["source_corpus_sha256"], hashlib.sha256(source_bytes).hexdigest())
            self.assertEqual(result["generation_id"], manifest["generation_id"])
            self.assertEqual(result["document_counts"], manifest["document_counts"])

    def test_verifier_manifest_loader_rejects_duplicate_keys_and_nonfinite_constants(self):
        for mutation in ("duplicate", "nonfinite"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                source, output, manifest, _ = self._prepare(Path(temp))
                generation = output / "generations" / manifest["generation_id"]
                manifest_path = generation / "manifest.json"
                raw = manifest_path.read_text(encoding="utf-8")
                if mutation == "duplicate":
                    marker = '"schema":'
                    self.assertIn(marker, raw)
                    raw = raw.replace(marker, '"schema": "adgi-native-corpus-shards-v4", ' + marker, 1)
                else:
                    raw = raw[:-1] + ', "unexpected_nonfinite": NaN}'
                manifest_path.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid strict JSON"):
                    shard_verifier.verify_source_to_shards(source, output)

    def test_verifier_does_not_call_training_manifest_loader(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, _, _ = self._prepare(Path(temp))
            with mock.patch.object(
                streaming_trainer, "_load_manifest",
                side_effect=AssertionError("training manifest loader must not be called"),
            ):
                result = shard_verifier.verify_source_to_shards(source, output)
            self.assertTrue(result["valid"])

    def test_v5_verifier_does_not_call_preparer_reader_or_split_helper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            rows = [
                {"document_id": f"independent-{index}", "text": f"independent verifier document {index}"}
                for index in range(240)
            ]
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "shards"
            manifest = prepare_shards(source, output, split_strategy="group_aware")
            self.assertEqual(manifest["schema"], "adgi-native-corpus-shards-v5")

            with (
                mock.patch.object(
                    shard_preparer, "_iter_records",
                    side_effect=AssertionError("verifier called preparer source reader"),
                ),
                mock.patch.object(
                    shard_preparer, "_split_for_digest",
                    side_effect=AssertionError("verifier called preparer split helper"),
                ),
            ):
                result = verify_source_to_shards(source, output)

            self.assertTrue(result["valid"])
            self.assertEqual(result["component_count"], manifest["split"]["component_count"])

    def test_legacy_v4_generation_remains_verifiable_without_provenance_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, manifest, _ = self._prepare(Path(temp))
            generation = output / "generations" / manifest["generation_id"]
            manifest_path = generation / "manifest.json"
            legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
            legacy.pop("source_provenance", None)
            manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
            (generation / "source_provenance.jsonl").unlink()
            result = verify_source_to_shards(source, output)
            self.assertTrue(result["valid"])
            self.assertFalse(result["source_provenance_verified"])
            self.assertIsNone(result["source_provenance_sha256"])

    def test_rejects_removed_provenance_binding_when_sidecar_still_exists(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, manifest, _ = self._prepare(Path(temp))
            generation = output / "generations" / manifest["generation_id"]
            manifest_path = generation / "manifest.json"
            current = json.loads(manifest_path.read_text(encoding="utf-8"))
            current.pop("source_provenance")
            manifest_path.write_text(json.dumps(current), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sidecar exists but its manifest binding is missing"):
                verify_source_to_shards(source, output)

    def test_rejects_different_original_source_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output, _, _ = self._prepare(root)
            other = root / "other.jsonl"
            other.write_bytes(source.read_bytes().replace(b"proof 4", b"proof X", 1))
            with self.assertRaisesRegex(ValueError, "source corpus SHA-256 does not match"):
                verify_source_to_shards(other, output)

    def test_rejects_forged_source_provenance_even_if_manifest_digest_is_updated(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, manifest, _ = self._prepare(Path(temp))
            generation = output / "generations" / manifest["generation_id"]
            sidecar = generation / "source_provenance.jsonl"
            lines = sidecar.read_text(encoding="utf-8").splitlines()
            forged = json.loads(lines[0])
            forged["document_family_id"] = "forged-family"
            lines[0] = json.dumps(forged, ensure_ascii=False, separators=(",", ":"))
            sidecar.write_text("\n".join(lines) + "\n", encoding="utf-8")
            updated = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
            updated["source_provenance"]["sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            (generation / "manifest.json").write_text(json.dumps(updated), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source provenance sidecar differs from source corpus metadata"):
                verify_source_to_shards(source, output)

    def test_rejects_shard_membership_tampering_even_if_manifest_hash_is_updated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output, manifest, _ = self._prepare(root)
            generation = output / "generations" / manifest["generation_id"]
            shard_path = generation / "train.jsonl"
            shard_bytes = shard_path.read_bytes()
            self.assertIn(b"source", shard_bytes)
            shard_path.write_bytes(shard_bytes.replace(b"source", b"tamper", 1))
            updated = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
            updated["shard_sha256"]["train"] = hashlib.sha256(shard_path.read_bytes()).hexdigest()
            (generation / "manifest.json").write_text(json.dumps(updated), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train shard content or split membership differs"):
                verify_source_to_shards(source, output)


if __name__ == "__main__":
    unittest.main()
