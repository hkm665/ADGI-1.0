import json
import struct
import tempfile
import unittest
from pathlib import Path

from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit
from adgi.streaming_jsonl import iter_document_text_spools
from experiments.adgi_model_output.iter_native_corpus_examples import iter_shard_examples


class StreamingJsonlTests(unittest.TestCase):
    def setUp(self):
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("人工智能", DICTIONARY_CODE_BASE + 1, "word", "zh"),
            InformationUnit("machine learning", DICTIONARY_CODE_BASE + 2, "phrase", "en"),
        ])

    def test_streams_escaped_unicode_text_to_utf32_spool(self):
        text = '人工智能🙂\nquote: " slash: \\\\ tab:\t'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "records.jsonl"
            path.write_text(json.dumps({"extra": {"x": [1, True, None], "large_ignored": "x" * 100000}, "text": text, "document_id": "doc-1"}) + "\n", encoding="utf-8")
            rows = iter_document_text_spools(path, chunk_size=256)
            doc_id, spool, count = next(rows)
            try:
                raw = spool.read()
                decoded = "".join(chr(item[0]) for item in struct.iter_unpack("<I", raw))
                self.assertEqual(doc_id, "doc-1")
                self.assertEqual(decoded, text)
                self.assertEqual(count, len(text))
            finally:
                spool.close()
                rows.close()

    def test_optional_raw_record_spool_preserves_all_metadata(self):
        record = json.dumps(
            {"meta": {"nested": [1, True, "large\\\\value"]},
             "text": "汉字🙂\nline", "document_id": "raw-1"},
            ensure_ascii=False, separators=(",", ":"),
        ) + "\r\n"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "raw.jsonl"
            path.write_bytes(record.encode("utf-8"))
            rows = iter_document_text_spools(path, chunk_size=256, include_raw=True)
            doc_id, text_spool, count, raw_spool = next(rows)
            try:
                self.assertEqual(doc_id, "raw-1")
                self.assertEqual(raw_spool.read(), record.encode("utf-8"))
                self.assertEqual(count, len("汉字🙂\nline"))
            finally:
                text_spool.close()
                raw_spool.close()
                rows.close()

    def test_optional_provenance_metadata_is_extracted_without_materializing_text(self):
        record = {
            "document_id": "doc-meta",
            "source_document_id": "source-42",
            "document_family_id": "family-7",
            "canonical_url": None,
            "text": "very long " * 2000,
            "unrelated": {"ignored": [1, 2, 3]},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metadata.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            rows = iter_document_text_spools(path, chunk_size=256, include_metadata=True)
            doc_id, spool, count, metadata = next(rows)
            try:
                self.assertEqual(doc_id, "doc-meta")
                self.assertEqual(metadata, {
                    "source_document_id": "source-42",
                    "document_family_id": "family-7",
                })
                self.assertEqual(count, len(record["text"]))
                self.assertGreater(len(spool.read()), 0)
            finally:
                spool.close()
                rows.close()

    def test_rejects_non_string_provenance_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-metadata.jsonl"
            path.write_text(json.dumps({
                "document_id": "doc-bad",
                "text": "valid text",
                "document_family_id": 123,
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "document_family_id must be a JSON string"):
                list(iter_document_text_spools(path, chunk_size=256, include_metadata=True))

    def test_rejects_oversized_provenance_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "oversized-metadata.jsonl"
            path.write_text(json.dumps({
                "document_id": "doc-large",
                "text": "valid text",
                "source_document_id": "x" * 4097,
            }) + "\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds the 4096-character metadata limit"):
                list(iter_document_text_spools(path, chunk_size=256, include_metadata=True))

    def test_streaming_shard_iterator_matches_in_memory_reference(self):
        text = ("人工智能 machine learning 🙂\n" * 150)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.jsonl"
            path.write_text(json.dumps({"document_id": "long-doc", "text": text}) + "\n", encoding="utf-8")
            actual = list(iter_shard_examples(path, self.codec, max_input_length=11, json_chunk_size=256))
            payload = self.codec.encode(text, add_bos=False, add_eos=False)
            expected = []
            for chunk_index, start in enumerate(range(0, len(payload), 10)):
                sequence = [1, *payload[start:start + 10], 2]
                expected.append({"document_id": "long-doc", "chunk_index": chunk_index, "input": sequence[:-1], "target": sequence[1:]})
            self.assertEqual(actual, expected)

    def test_rejects_whitespace_only_and_multiline_jsonl_records(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            path.write_text('{"document_id":"x","text":"   "}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-whitespace"):
                list(iter_document_text_spools(path, chunk_size=256))
            path.write_text('{"document_id":"x",\n"text":"value"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_document_text_spools(path, chunk_size=256))

    def test_rejects_unpaired_surrogate_and_duplicate_required_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            path.write_text('{"document_id":"x","text":"\\ud800"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "surrogate"):
                list(iter_document_text_spools(path, chunk_size=256))
            path.write_text('{"document_id":"x","text":"a","text":"b"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(iter_document_text_spools(path, chunk_size=256))


if __name__ == "__main__":
    unittest.main()
