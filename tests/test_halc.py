import unittest

from adgi.halc import DictionaryEntry, HALCTokenizer, mine_ngram_entries, token_count_report


class HALCTokenizerTests(unittest.TestCase):
    def test_lossless_round_trip_multilingual_and_unknown_unicode(self):
        tokenizer = HALCTokenizer([
            DictionaryEntry("人工智能", "word", 10, "zh"),
            DictionaryEntry("自然语言处理", "phrase", 5, "zh"),
            DictionaryEntry("machine learning", "phrase", 4, "en"),
            DictionaryEntry("亡羊补牢", "idiom", 3, "zh"),
        ])
        samples = [
            "人工智能模型需要学习。",
            "自然语言处理与machine learning。",
            "亡羊补牢，犹未为晚。",
            "新字𠮷、emoji🙂、tabs\t和换行\n都必须保留。",
            "",
        ]
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_dynamic_programming_prefers_global_minimum_token_count(self):
        tokenizer = HALCTokenizer([
            DictionaryEntry("人工智能", frequency=20),
            DictionaryEntry("智能模型", frequency=20),
            DictionaryEntry("人工智能模型", frequency=3),
        ])
        text = "人工智能模型"
        ids = tokenizer.encode(text, add_bos=False)
        self.assertEqual(len(ids), 1)
        self.assertEqual(tokenizer.decode(ids), text)

    def test_offsets_cover_original_text_without_gaps(self):
        tokenizer = HALCTokenizer([DictionaryEntry("员工考勤", frequency=9)])
        text = "员工考勤记录🙂"
        spans = tokenizer.encode_with_offsets(text, add_bos=False, add_eos=True)
        real = sorted(set((start, end) for token, start, end in spans if token != tokenizer.EOS))
        self.assertEqual(real[0][0], 0)
        self.assertEqual(real[-1][1], len(text))
        for left, right in zip(real, real[1:]):
            self.assertEqual(left[1], right[0])
        self.assertEqual(tokenizer.decode([token for token, _, _ in spans]), text)

    def test_dictionary_order_and_metadata_are_deterministic(self):
        first = HALCTokenizer([
            DictionaryEntry("人工智能", frequency=10),
            DictionaryEntry("机器学习", frequency=8),
        ])
        second = HALCTokenizer([
            DictionaryEntry("机器学习", frequency=8),
            DictionaryEntry("人工智能", frequency=10),
        ])
        self.assertEqual(first.to_metadata(), second.to_metadata())
        restored = HALCTokenizer.from_metadata(first.to_metadata())
        self.assertEqual(restored.encode("人工智能和机器学习"), first.encode("人工智能和机器学习"))

    def test_rejects_duplicate_surface_and_tampered_metadata(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            HALCTokenizer([
                DictionaryEntry("苹果", "word"),
                DictionaryEntry("苹果", "idiom"),
            ])
        tokenizer = HALCTokenizer([DictionaryEntry("苹果", frequency=4)])
        metadata = tokenizer.to_metadata()
        metadata["entries"][0]["frequency"] = 999
        with self.assertRaisesRegex(ValueError, "digest"):
            HALCTokenizer.from_metadata(metadata)

    def test_mining_does_not_cross_document_boundaries_and_is_deterministic(self):
        docs = ["人工智能模型", "人工智能模型", "人工智能模型", "处理自然语言"]
        entries_a = mine_ngram_entries(docs, min_frequency=3, max_chars=6, max_entries=100)
        entries_b = mine_ngram_entries(docs, min_frequency=3, max_chars=6, max_entries=100)
        self.assertEqual(entries_a, entries_b)
        self.assertIn("人工智能", {entry.surface for entry in entries_a})
        self.assertNotIn("模型处理", {entry.surface for entry in entries_a})

    def test_ngram_miner_counts_non_overlapping_occurrences(self):
        entries = mine_ngram_entries(["aaaaaa"], min_frequency=2, max_chars=2, max_entries=10)
        frequencies = {entry.surface: entry.frequency for entry in entries}
        self.assertEqual(frequencies["aa"], 3)

    def test_report_distinguishes_token_savings_from_storage_claim(self):
        tokenizer = HALCTokenizer([DictionaryEntry("人工智能", frequency=10)])
        report = token_count_report("人工智能人工智能", tokenizer)
        self.assertLess(report["halc_token_count"], report["utf8_byte_fallback_token_count"])
        self.assertNotIn("storage_compression_ratio", report)


if __name__ == "__main__":
    unittest.main()
