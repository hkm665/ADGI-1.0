import unittest

from adgi.native_pretrain import _build_tokenizer_corpus
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_pretrain_generation import (
    _generation_metrics,
    _select_stratified_documents,
)
from adgi.native_data import TextDocument


class NativePretrainingQualityTests(unittest.TestCase):
    def test_tokenizer_sample_is_deterministic_and_language_stratified(self):
        docs = [
            TextDocument(f"zh-{i}", "中文自然语言样本" * 40, "test")
            for i in range(8)
        ] + [
            TextDocument(f"en-{i}", "English natural language sample " * 40, "test")
            for i in range(8)
        ]
        first = _build_tokenizer_corpus(docs, include_context=False, max_bytes=4096, seed=23)
        second = _build_tokenizer_corpus(docs, include_context=False, max_bytes=4096, seed=23)
        self.assertEqual(first, second)
        counts = {"zh": 0, "en": 0}
        for sample in first:
            if any("\\u3400" <= c <= "\\u9fff" for c in sample):
                counts["zh"] += len(sample.encode("utf-8"))
            elif any(c.isascii() and c.isalpha() for c in sample):
                counts["en"] += len(sample.encode("utf-8"))
        self.assertGreater(counts["zh"], 0)
        self.assertGreater(counts["en"], 0)
        self.assertLessEqual(sum(counts.values()), 4096)

    def test_tokenizer_strict_round_trip_for_mixed_unicode(self):
        samples = [
            "中文自然语言，标点！",
            "English, numbers 123 and punctuation!",
            "中英混合 ADGI-1.0：测试🙂",
            "tabs\\tspaces  and newlines\\n",
        ]
        tokenizer = ByteBPETokenizer.train(samples * 3, vocab_size=400)
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample), errors="strict"), sample)

    def test_heldout_selection_is_reproducible_and_language_stratified(self):
        docs = [
            TextDocument("z1", "中文样本甲乙丙", "test"),
            TextDocument("z2", "中文样本丁戊己", "test"),
            TextDocument("e1", "English sample one", "test"),
            TextDocument("e2", "English sample two", "test"),
        ]
        first = _select_stratified_documents(docs, samples=4, seed=7)
        second = _select_stratified_documents(docs, samples=4, seed=7)
        self.assertEqual([d.document_id for d in first], [d.document_id for d in second])
        self.assertEqual({"zh", "en"}, {
            "zh" if any("\\u3400" <= c <= "\\u9fff" for c in d.text) else "en"
            for d in first
        })

    def test_generation_metrics_detect_repeated_ngrams(self):
        metrics = _generation_metrics([1, 2, 3, 1, 2, 3, 1, 2, 3])
        self.assertGreater(metrics["repeated_ngram_ratio"], 0.0)
        self.assertLess(metrics["unique_token_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
