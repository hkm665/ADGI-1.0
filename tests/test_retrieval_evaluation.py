import unittest
from dataclasses import dataclass

from adgi.retrieval_evaluation import evaluate_retrievers


@dataclass
class Evidence:
    record_id: str


@dataclass
class Hit:
    evidence: Evidence


class FakeRetriever:
    def __init__(self, ids):
        self.ids = ids
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return [Hit(Evidence(item)) for item in self.ids]


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{
            "case_id": "heldout-1",
            "query": "how does attention work",
            "domain": "ml",
            "knowledge_kind": "semantic_foundation",
            "entities": ["attention"],
            "trusted_scope": {"tenant": "test", "domain": "ml"},
            "relevant_record_ids": ["doc-good", "doc-also-good"],
        }]

    def test_metrics_and_gold_label_is_not_sent_to_provider(self):
        provider = FakeRetriever(["doc-noise", "doc-good", "doc-also-good"])
        result = evaluate_retrievers(self.cases, {"bm25": provider}, k_values=(1, 3))
        self.assertAlmostEqual(result["retrievers"]["bm25"]["summary"]["1"]["recall"], 0.0)
        self.assertAlmostEqual(result["retrievers"]["bm25"]["summary"]["3"]["recall"], 1.0)
        self.assertAlmostEqual(result["retrievers"]["bm25"]["summary"]["3"]["precision"], 2 / 3)
        self.assertAlmostEqual(result["retrievers"]["bm25"]["summary"]["3"]["mrr"], 0.5)
        self.assertNotIn("relevant_record_ids", provider.calls[0])
        self.assertIs(provider.calls[0]["authorization_required"], True)

    def test_compares_bm25_dense_and_hybrid_on_identical_cases(self):
        providers = {
            "bm25": FakeRetriever(["doc-noise", "doc-good"]),
            "dense": FakeRetriever(["doc-good", "doc-noise"]),
            "hybrid": FakeRetriever(["doc-also-good", "doc-good"]),
        }
        result = evaluate_retrievers(self.cases, providers, k_values=(1, 2))
        summaries = result["retrievers"]
        self.assertEqual(summaries["bm25"]["summary"]["1"]["hit_rate"], 0.0)
        self.assertEqual(summaries["dense"]["summary"]["1"]["hit_rate"], 1.0)
        self.assertEqual(summaries["hybrid"]["summary"]["1"]["hit_rate"], 1.0)
        for provider in providers.values():
            self.assertEqual(len(provider.calls), 1)

    def test_rejects_duplicate_hits(self):
        with self.assertRaisesRegex(ValueError, "duplicate record_id"):
            evaluate_retrievers({"bad": FakeRetriever(["doc-good", "doc-good"])}, self.cases)

    def test_rejects_missing_gold_labels(self):
        bad = [dict(self.cases[0], relevant_record_ids=[])]
        with self.assertRaisesRegex(ValueError, "relevant_record_ids"):
            evaluate_retrievers({"ok": FakeRetriever(["doc-good"])}, bad)

    def test_rejects_invalid_k(self):
        with self.assertRaisesRegex(ValueError, "positive integers"):
            evaluate_retrievers({"ok": FakeRetriever(["doc-good"])}, self.cases, k_values=(0,))


if __name__ == "__main__":
    unittest.main()
