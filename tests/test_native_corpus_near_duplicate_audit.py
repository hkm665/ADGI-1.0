import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import experiments.adgi_model_output.audit_native_corpus_near_duplicates as near_duplicate_module
from experiments.adgi_model_output.audit_native_corpus_near_duplicates import (
    _iter_shingles,
    audit_near_duplicates,
)


class NativeCorpusNearDuplicateAuditTests(unittest.TestCase):
    def _write_corpus(self, root: Path, rows):
        path = root / "corpus.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_detects_near_duplicate_and_marks_cross_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = (
                "the quick brown fox jumps over the lazy dog and then returns "
                "to the forest to rest beside the river every single evening"
            )
            changed = base.replace("quick brown fox", "swift brown fox")
            corpus = self._write_corpus(root, [
                {"document_id": "near-a", "text": base},
                {"document_id": "near-b", "text": changed},
                {"document_id": "exact-copy", "text": base},
                {"document_id": "unrelated", "text": "database transaction isolation and distributed consensus protocols"},
            ])
            result = audit_near_duplicates(corpus, threshold=0.75, shingle_size=4)
            self.assertTrue(result["valid"])
            self.assertTrue(result["complete"])
            self.assertEqual(result["document_count"], 4)
            self.assertEqual(result["source_corpus_sha256"], hashlib.sha256(corpus.read_bytes()).hexdigest())
            self.assertEqual(result["source_corpus_bytes"], corpus.stat().st_size)
            self.assertAlmostEqual(result["split_fractions"]["train"], 0.8)
            self.assertAlmostEqual(result["split_fractions"]["validation"], 0.1)
            self.assertAlmostEqual(result["split_fractions"]["test"], 0.1)
            pairs = {
                frozenset((item["document_id_a"], item["document_id_b"]))
                for item in result["candidates"]
            }
            self.assertIn(frozenset(("near-a", "near-b")), pairs)
            self.assertNotIn(frozenset(("near-a", "exact-copy")), pairs)
            self.assertTrue(all(item["jaccard_similarity"] >= 0.75 for item in result["candidates"]))
            self.assertTrue(all(
                item["cross_split"] == (item["split_a"] != item["split_b"])
                for item in result["candidates"]
            ))
            self.assertEqual(
                result["cross_split_candidate_count"],
                sum(item["cross_split"] for item in result["candidates"]),
            )

    def test_shingles_cross_io_chunk_boundaries(self):
        import io
        spool = io.BytesIO(b"abcdefghij")
        actual = list(_iter_shingles(spool, 4, chunk_size=5))
        self.assertEqual(actual, [b"abcd", b"bcde", b"cdef", b"defg", b"efgh", b"fghi", b"ghij"])

    def test_candidate_limit_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            text = "a long shared phrase that should produce many similar shingles for matching"
            corpus = self._write_corpus(root, [
                {"document_id": f"doc-{i}", "text": text + f" unique tail {i}"}
                for i in range(5)
            ])
            with self.assertRaisesRegex(RuntimeError, "candidate-pair limit exceeded"):
                audit_near_duplicates(
                    corpus, threshold=0.5, shingle_size=4, candidate_pair_limit=2
                )

    def test_rejects_duplicate_document_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = self._write_corpus(Path(temp), [
                {"document_id": "duplicate-id", "text": "first content with enough characters"},
                {"document_id": "duplicate-id", "text": "second content with enough characters"},
            ])
            with self.assertRaisesRegex(ValueError, "duplicate document_id"):
                audit_near_duplicates(corpus, shingle_size=4)

    def test_rejects_source_mutation_during_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = self._write_corpus(root, [
                {"document_id": f"doc-{i}", "text": f"unique source text record number {i}"}
                for i in range(8)
            ])
            real_iter = near_duplicate_module._iter_records

            def mutate_after_read(path, *, chunk_size):
                yield from real_iter(path, chunk_size=chunk_size)
                Path(path).write_bytes(Path(path).read_bytes() + b'{"document_id":"late","text":"late record"}\\n')

            with mock.patch.object(near_duplicate_module, "_iter_records", side_effect=mutate_after_read):
                with self.assertRaisesRegex(RuntimeError, "source corpus changed during near-duplicate audit"):
                    audit_near_duplicates(corpus, shingle_size=4)

    def test_rejects_boolean_and_invalid_parameters(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = self._write_corpus(Path(temp), [{"document_id": "a", "text": "some text content"}])
            with self.assertRaisesRegex(ValueError, "threshold"):
                audit_near_duplicates(corpus, threshold=True)
            with self.assertRaisesRegex(ValueError, "shingle_size"):
                audit_near_duplicates(corpus, shingle_size=True)


if __name__ == "__main__":
    unittest.main()
