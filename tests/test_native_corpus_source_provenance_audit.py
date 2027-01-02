import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.audit_native_corpus_source_provenance import (
    audit_source_provenance_leakage,
)


class NativeCorpusSourceProvenanceAuditTests(unittest.TestCase):
    def _fixture(self, root):
        source = root / "source.jsonl"
        rows = [
            {"document_id": f"doc-{i}", "text": f"independent corpus text document number {i} with distinct material", "source_document_id": f"source-doc-{i}", "document_family_id": "family-shared"}
            for i in range(80)
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        shard_root = root / "shards"
        manifest = prepare_shards(source, shard_root)
        split_by_id = {}
        for split in ("train", "validation", "test"):
            with (shard_root / "generations" / manifest["generation_id"] / f"{split}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    split_by_id[json.loads(line)["document_id"]] = split
        cross_pair = None
        ids = list(split_by_id)
        for left in ids:
            for right in ids:
                if split_by_id[left] != split_by_id[right]:
                    cross_pair = (left, right)
                    break
            if cross_pair:
                break
        self.assertIsNotNone(cross_pair)
        sidecar = shard_root / "generations" / manifest["generation_id"] / "source_provenance.jsonl"
        return shard_root, manifest, sidecar, set(ids)

    def _refresh_manifest_provenance_digest(self, shard_root, manifest, sidecar):
        manifest_path = shard_root / "generations" / manifest["generation_id"] / "manifest.json"
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        current["source_provenance"]["sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
        current["source_provenance"]["document_rows"] = len(sidecar.read_text(encoding="utf-8").splitlines())
        manifest_path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def test_detects_cross_split_source_family(self):
        with tempfile.TemporaryDirectory() as temp:
            shard_root, manifest, sidecar, pair = self._fixture(Path(temp))
            result = audit_source_provenance_leakage(shard_root, generation_id=manifest["generation_id"])
            self.assertTrue(result["valid"])
            self.assertTrue(result["complete"])
            self.assertEqual(result["cross_split_identity_group_count"], 1)
            finding = result["findings"][0]
            self.assertEqual(finding["identity_field"], "document_family_id")
            self.assertEqual({row["document_id"] for row in finding["documents"]}, pair)

    def test_rejects_generation_sidecar_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            shard_root, manifest, sidecar, _ = self._fixture(Path(temp))
            sidecar.write_bytes(sidecar.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "generation source provenance sidecar SHA-256 mismatch"):
                audit_source_provenance_leakage(shard_root, generation_id=manifest["generation_id"])

    def test_rejects_sidecar_missing_document(self):
        with tempfile.TemporaryDirectory() as temp:
            shard_root, manifest, sidecar, _ = self._fixture(Path(temp))
            rows = sidecar.read_text(encoding="utf-8").splitlines()
            sidecar.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
            self._refresh_manifest_provenance_digest(shard_root, manifest, sidecar)
            with self.assertRaisesRegex(ValueError, "exactly one row per shard document"):
                audit_source_provenance_leakage(shard_root, generation_id=manifest["generation_id"])

    def test_rejects_duplicate_provenance_document_id(self):
        with tempfile.TemporaryDirectory() as temp:
            shard_root, manifest, sidecar, _ = self._fixture(Path(temp))
            rows = sidecar.read_text(encoding="utf-8").splitlines()
            rows[-1] = rows[0]
            sidecar.write_text("\n".join(rows) + "\n", encoding="utf-8")
            self._refresh_manifest_provenance_digest(shard_root, manifest, sidecar)
            with self.assertRaisesRegex(ValueError, "duplicate provenance document_id"):
                audit_source_provenance_leakage(shard_root, generation_id=manifest["generation_id"])

    def test_rejects_shard_hash_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            shard_root, manifest, sidecar, _ = self._fixture(Path(temp))
            shard = shard_root / "generations" / manifest["generation_id"] / "train.jsonl"
            shard.write_bytes(shard.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "shard SHA-256 mismatch"):
                audit_source_provenance_leakage(shard_root, generation_id=manifest["generation_id"])


if __name__ == "__main__":
    unittest.main()
