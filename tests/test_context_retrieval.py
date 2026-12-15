import unittest

from adgi.context_intake import ingest_request_context
from adgi.context_retrieval import retrieve_context_chunks


class ContextRetrievalTests(unittest.TestCase):
    def test_ranks_exact_phrase_and_returns_original_byte_provenance(self):
        source = (
            "架构概览：系统采用分层处理。\n\n"
            "故障记录：KV cache 在长上下文场景发生显存溢出。\n\n"
            "会议记录：下周讨论排期。"
        )
        manifest = ingest_request_context(source, min_bytes=1, max_bytes=4096, chunk_bytes=48)
        result = retrieve_context_chunks(manifest, "KV cache 长上下文", top_k=3)
        self.assertGreaterEqual(result["returned_count"], 1)
        first = result["results"][0]
        self.assertIn("KV cache", first["text"])
        raw = source.encode("utf-8")
        self.assertEqual(
            raw[first["start_byte"]:first["end_byte"]].decode("utf-8"),
            first["text"],
        )
        self.assertEqual(first["rank"], 1)
        self.assertEqual(result["retrieval_mode"], "deterministic_lexical_bm25")

    def test_cjk_character_terms_retrieve_chinese_evidence(self):
        source = "第一段介绍模型训练。\n\n第二段讨论上下文压缩与分层检索。\n\n第三段介绍用户界面。"
        manifest = ingest_request_context(source, min_bytes=1, max_bytes=4096, chunk_bytes=32)
        result = retrieve_context_chunks(manifest, "上下文压缩", top_k=2)
        self.assertTrue(result["results"])
        self.assertIn("上下文压缩", result["results"][0]["text"])

    def test_results_are_deterministic_and_ties_use_source_order(self):
        source = "alpha evidence\n\nbeta evidence\n\nalpha evidence"
        manifest = ingest_request_context(source, min_bytes=1, max_bytes=4096, chunk_bytes=16)
        first = retrieve_context_chunks(manifest, "evidence alpha", top_k=10)
        second = retrieve_context_chunks(manifest, "evidence alpha", top_k=10)
        self.assertEqual(first, second)
        indices = [item["chunk_index"] for item in first["results"]]
        self.assertEqual(indices, sorted(indices))

    def test_tampered_manifest_is_rejected_before_retrieval(self):
        manifest = ingest_request_context("alpha evidence", min_bytes=1, max_bytes=100)
        forged = {**manifest, "chunks": [dict(chunk) for chunk in manifest["chunks"]]}
        forged["chunks"][0]["text"] = "forged evidence"
        with self.assertRaises(ValueError):
            retrieve_context_chunks(forged, "evidence")

    def test_rejects_empty_query_and_unbounded_limits(self):
        manifest = ingest_request_context("alpha evidence", min_bytes=1, max_bytes=100)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            retrieve_context_chunks(manifest, "   ")
        with self.assertRaisesRegex(ValueError, "bounded"):
            retrieve_context_chunks(manifest, "alpha", top_k=51)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            retrieve_context_chunks(manifest, "alpha", top_k=True)

    def test_no_match_returns_empty_candidates_not_fabricated_evidence(self):
        manifest = ingest_request_context("alpha evidence", min_bytes=1, max_bytes=100)
        result = retrieve_context_chunks(manifest, "quantum chromodynamics")
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["results"], [])


if __name__ == "__main__":
    unittest.main()
