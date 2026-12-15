import hashlib
import json
import unittest

from adgi.context_intake import (
    DEFAULT_MAX_REQUEST_BYTES,
    MIN_REQUEST_BYTES,
    ingest_request_context,
    profile_context_manifest,
    reconstruct_request_context,
    retrieve_source_span,
    verify_context_manifest,
)


class RequestContextIntakeTests(unittest.TestCase):
    def test_default_policy_accepts_ordinary_small_requests(self):
        text = "普通的短请求也必须能够正常接收。"
        manifest = ingest_request_context(text)
        self.assertEqual(reconstruct_request_context(manifest), text)
        self.assertEqual(manifest["min_request_bytes"], 1)
        self.assertEqual(manifest["max_request_bytes"], DEFAULT_MAX_REQUEST_BYTES)

    def test_rejects_lone_unicode_surrogate_as_explicit_value_error(self):
        with self.assertRaisesRegex(ValueError, "surrogate"):
            ingest_request_context("\\ud800")

    def test_accepts_exact_600_kib_multibyte_payload_without_loss(self):
        text = "汉" * (MIN_REQUEST_BYTES // 3)
        self.assertEqual(len(text.encode("utf-8")), MIN_REQUEST_BYTES)
        manifest = ingest_request_context(text, chunk_bytes=8192)
        self.assertEqual(manifest["source_byte_length"], MIN_REQUEST_BYTES)
        self.assertEqual(manifest["chunking_policy"], "paragraph-first-utf8-safe-contiguous-v1")
        self.assertEqual(reconstruct_request_context(manifest), text)
        raw = verify_context_manifest(manifest)
        self.assertEqual(len(raw), MIN_REQUEST_BYTES)
        self.assertEqual(raw, text.encode("utf-8"))

    def test_rejects_below_minimum_and_above_maximum_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "below minimum"):
            ingest_request_context("x" * 100, min_bytes=101, max_bytes=1000)
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            ingest_request_context("x" * 1001, min_bytes=1, max_bytes=1000)

    def test_rejects_invalid_utf8_and_non_text_payloads(self):
        with self.assertRaisesRegex(ValueError, "valid UTF-8"):
            ingest_request_context(b"\\xff\\xfe", min_bytes=1)
        with self.assertRaises(TypeError):
            ingest_request_context(123, min_bytes=1)

    def test_chunk_ranges_are_contiguous_and_prefer_paragraph_boundaries(self):
        payload = ("alpha\\n\\nbeta\\n\\ngamma\\n\\n" * 20).encode("utf-8")
        manifest = ingest_request_context(payload, min_bytes=1, max_bytes=10000, chunk_bytes=32)
        chunks = manifest["chunks"]
        self.assertTrue(chunks[0]["text"].endswith("\\n\\n"))
        self.assertEqual(chunks[0]["start_byte"], 0)
        self.assertEqual(chunks[-1]["end_byte"], len(payload))
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left["end_byte"], right["start_byte"])
        self.assertEqual(b"".join(chunk["text"].encode("utf-8") for chunk in chunks), payload)

    def test_paragraph_and_line_boundaries_never_exceed_chunk_budget(self):
        payload = ("abcdefghij\\n\\n" + "klmnopqrst\\n" + "汉🙂" * 40).encode("utf-8")
        target = 16
        manifest = ingest_request_context(
            payload, min_bytes=1, max_bytes=10000, chunk_bytes=target
        )
        self.assertTrue(all(chunk["byte_length"] <= target for chunk in manifest["chunks"]))
        self.assertEqual(reconstruct_request_context(manifest), payload.decode("utf-8"))

    def test_retrieves_exact_original_span_and_rejects_mid_codepoint_offsets(self):
        payload = "A汉🙂C".encode("utf-8")
        manifest = ingest_request_context(payload, min_bytes=1, max_bytes=100, chunk_bytes=8)
        start = len("A".encode("utf-8"))
        end = start + len("汉🙂".encode("utf-8"))
        self.assertEqual(retrieve_source_span(manifest, start, end), "汉🙂")
        with self.assertRaisesRegex(ValueError, "align to UTF-8"):
            retrieve_source_span(manifest, start + 1, end)

    def test_detects_chunk_or_manifest_tampering(self):
        manifest = ingest_request_context("hello world" * 10, min_bytes=1, max_bytes=1000, chunk_bytes=32)
        tampered = {**manifest, "chunks": [dict(item) for item in manifest["chunks"]]}
        tampered["chunks"][0]["text"] += "!"
        with self.assertRaisesRegex(ValueError, "chunk byte length|chunk digest|manifest digest"):
            verify_context_manifest(tampered)

    def test_rejects_noncanonical_chunk_ids_and_boolean_indices(self):
        manifest = ingest_request_context("hello world" * 10, min_bytes=1, max_bytes=1000, chunk_bytes=32)

        def resign(value):
            unsigned = {key:value for key,value in value.items() if key != "manifest_sha256"}
            value["manifest_sha256"] = hashlib.sha256(
                json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()

        forged_id = {**manifest, "chunks": [dict(item) for item in manifest["chunks"]]}
        forged_id["chunks"][0]["chunk_id"] = "forged"
        resign(forged_id)
        with self.assertRaisesRegex(ValueError, "indices and IDs"):
            verify_context_manifest(forged_id)

        boolean_index = {**manifest, "chunks": [dict(item) for item in manifest["chunks"]]}
        boolean_index["chunks"][0]["index"] = True
        resign(boolean_index)
        with self.assertRaisesRegex(ValueError, "indices and IDs"):
            verify_context_manifest(boolean_index)

    def test_rejects_chunk_larger_than_declared_target_budget(self):
        manifest = ingest_request_context("hello world" * 10, min_bytes=1, max_bytes=1000, chunk_bytes=32)
        tampered = {**manifest, "chunks": [dict(item) for item in manifest["chunks"]]}
        tampered["target_chunk_bytes"] = 4
        unsigned = {key:value for key,value in tampered.items() if key != "manifest_sha256"}
        tampered["manifest_sha256"] = hashlib.sha256(
            json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        with self.assertRaisesRegex(ValueError, "exceeds the declared target_chunk_bytes"):
            verify_context_manifest(tampered)

    def test_profile_reports_full_byte_coverage_without_claiming_tokens(self):
        manifest = ingest_request_context("hello\\nworld" * 20, min_bytes=1, max_bytes=1000, chunk_bytes=32)
        report = profile_context_manifest(manifest)
        self.assertTrue(report["source_coverage_complete"])
        self.assertEqual(report["retained_source_bytes"], report["source_byte_length"])
        self.assertIsNone(report["token_count"])
        self.assertIsNone(report["model_active_window_tokens"])

    def test_rejects_invalid_limits(self):
        with self.assertRaisesRegex(ValueError, "chunk_bytes"):
            ingest_request_context("hello", min_bytes=1, max_bytes=10, chunk_bytes=3)
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            ingest_request_context("hello", min_bytes=10, max_bytes=5, chunk_bytes=4)


if __name__ == "__main__":
    unittest.main()
