import hashlib
import unittest
from dataclasses import replace

from adgi.request_context import (
    DEFAULT_MAX_REQUEST_BYTES,
    MIN_CONTEXT_INGRESS_BYTES,
    ingest_request_context,
)


class RequestContextTests(unittest.TestCase):
    def test_600_kib_mixed_utf8_payload_round_trips_exactly(self):
        source = ("中文段落\n" + "English paragraph with code: def f(x): return x\n" + '{"ok": true}\n') * 9000
        raw = source.encode("utf-8")
        self.assertGreaterEqual(len(raw), MIN_CONTEXT_INGRESS_BYTES)
        manifest = ingest_request_context(raw, chunk_bytes=4093)

        self.assertEqual(manifest.total_bytes, len(raw))
        self.assertEqual(manifest.source_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest.reconstruct_bytes(), raw)
        self.assertEqual(b"".join(c.text.encode("utf-8") for c in manifest.chunks), raw)
        self.assertEqual(manifest.chunks[0].start_byte, 0)
        self.assertEqual(manifest.chunks[-1].end_byte, len(raw))
        for left, right in zip(manifest.chunks, manifest.chunks[1:]):
            self.assertEqual(left.end_byte, right.start_byte)

    def test_byte_limit_rejects_without_silent_truncation(self):
        raw = b"x" * (DEFAULT_MAX_REQUEST_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "exceeds max_request_bytes"):
            ingest_request_context(raw)

    def test_invalid_utf8_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid UTF-8"):
            ingest_request_context(b"valid\xffinvalid")

    def test_non_text_input_and_invalid_limits_are_rejected(self):
        with self.assertRaises(TypeError):
            ingest_request_context(bytearray(b"x"))
        for kwargs in (
            {"max_request_bytes": True},
            {"max_request_bytes": 0},
            {"chunk_bytes": False},
            {"chunk_bytes": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ingest_request_context("x", **kwargs)

    def test_chunk_boundary_never_splits_multibyte_codepoint(self):
        source = ("甲乙丙丁戊己庚辛壬癸\n" * 100).encode("utf-8")
        manifest = ingest_request_context(source, chunk_bytes=11)
        self.assertEqual(manifest.reconstruct_bytes(), source)
        for chunk in manifest.chunks:
            self.assertEqual(chunk.text.encode("utf-8").decode("utf-8"), chunk.text)

    def test_manifest_detects_missing_or_tampered_chunk(self):
        manifest = ingest_request_context("alpha\nbeta\ngamma\n", chunk_bytes=6)
        missing = replace(manifest, chunks=manifest.chunks[:-1])
        with self.assertRaisesRegex(ValueError, "offsets|total byte count"):
            missing.reconstruct_bytes()

        first = manifest.chunks[0]
        tampered_first = replace(first, text=first.text + "!")
        tampered = replace(manifest, chunks=(tampered_first,) + manifest.chunks[1:])
        with self.assertRaisesRegex(ValueError, "digest validation"):
            tampered.reconstruct_bytes()

    def test_empty_payload_has_valid_empty_manifest(self):
        manifest = ingest_request_context(b"")
        self.assertEqual(manifest.total_bytes, 0)
        self.assertEqual(manifest.chunks, ())
        self.assertEqual(manifest.reconstruct_bytes(), b"")

    def test_string_and_bytes_inputs_have_identical_digest(self):
        text = "ADGI 上下文 intake\n"
        from_text = ingest_request_context(text)
        from_bytes = ingest_request_context(text.encode("utf-8"))
        self.assertEqual(from_text.source_sha256, from_bytes.source_sha256)
        self.assertEqual(from_text.reconstruct_bytes(), from_bytes.reconstruct_bytes())


if __name__ == "__main__":
    unittest.main()
