import unittest

from adgi.natural_language_codec import (
    CODE_WIDTH_BYTES, DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec, InformationUnit,
)


class FixedWidthNaturalLanguageCodecTests(unittest.TestCase):
    def setUp(self):
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("人工智能", DICTIONARY_CODE_BASE + 1, "word", "zh", "concept.ai"),
            InformationUnit("自然语言处理", DICTIONARY_CODE_BASE + 2, "phrase", "zh", "concept.nlp"),
            InformationUnit("machine learning", DICTIONARY_CODE_BASE + 3, "phrase", "en", "concept.ml"),
            InformationUnit("机器学习", DICTIONARY_CODE_BASE + 4, "word", "zh", "concept.ml"),
            InformationUnit("亡羊补牢", DICTIONARY_CODE_BASE + 5, "idiom", "zh"),
        ], version="2026.12.1")

    def test_direct_raw_text_encoding_round_trips_multilingual_content(self):
        samples = [
            "人工智能模型需要学习。",
            "自然语言处理与machine learning。",
            "机器学习、亡羊补牢。",
            "新字𠮷、emoji🙂、tabs\t和换行\n都必须保留。",
            "",
        ]
        for text in samples:
            codes = self.codec.encode(text)
            self.assertEqual(self.codec.decode(codes), text)
            self.assertTrue(all(0 <= code < 2**32 for code in codes))

    def test_fixed_width_pack_and_unpack_are_exactly_four_bytes_per_unit(self):
        codes = self.codec.encode("人工智能🙂", add_eos=True)
        packed = self.codec.pack(codes)
        self.assertEqual(len(packed), len(codes) * CODE_WIDTH_BYTES)
        self.assertEqual(self.codec.unpack(packed), codes)

    def test_larger_information_units_are_preferred_when_they_reduce_units(self):
        text = "自然语言处理与机器学习"
        codes = self.codec.encode(text, add_bos=False)
        self.assertEqual(codes[0], DICTIONARY_CODE_BASE + 2)
        self.assertEqual(codes[-1], DICTIONARY_CODE_BASE + 4)
        self.assertEqual(self.codec.decode(codes), text)

    def test_same_concept_can_link_language_specific_surface_units_without_forcing_lossy_decode(self):
        en = self.codec.encode("machine learning", add_bos=False)
        zh = self.codec.encode("机器学习", add_bos=False)
        self.assertNotEqual(en, zh)
        self.assertEqual(self.codec.decode(en), "machine learning")
        self.assertEqual(self.codec.decode(zh), "机器学习")
        self.assertEqual(self.codec.entries[2].concept_id, self.codec.entries[3].concept_id)

    def test_offsets_cover_source_without_gaps(self):
        text = "人工智能模型🙂"
        spans = self.codec.encode_with_offsets(text, add_bos=False, add_eos=True)
        self.assertEqual(spans[0][1], 0)
        self.assertEqual(spans[-2][2], len(text))
        self.assertEqual(self.codec.decode([code for code, _, _ in spans]), text)

    def test_metadata_round_trip_and_tamper_detection(self):
        metadata = self.codec.to_metadata()
        restored = FixedWidthNaturalLanguageCodec.from_metadata(metadata)
        self.assertEqual(restored.encode("自然语言处理"), self.codec.encode("自然语言处理"))
        metadata["entries"][0]["surface"] = "tampered"
        with self.assertRaisesRegex(ValueError, "digest"):
            FixedWidthNaturalLanguageCodec.from_metadata(metadata)

    def test_rejects_duplicate_surface_or_code_and_unapproved_entries(self):
        with self.assertRaisesRegex(ValueError, "duplicate information-unit surface"):
            FixedWidthNaturalLanguageCodec([
                InformationUnit("苹果", DICTIONARY_CODE_BASE + 1),
                InformationUnit("苹果", DICTIONARY_CODE_BASE + 2),
            ])
        with self.assertRaisesRegex(ValueError, "duplicate information-unit code"):
            FixedWidthNaturalLanguageCodec([
                InformationUnit("苹果", DICTIONARY_CODE_BASE + 1),
                InformationUnit("apple", DICTIONARY_CODE_BASE + 1),
            ])
        with self.assertRaisesRegex(ValueError, "only explicitly approved"):
            InformationUnit("候选词", DICTIONARY_CODE_BASE + 3, admission_status="candidate")

    def test_measure_reports_storage_and_sequence_metrics_separately(self):
        report = self.codec.measure("自然语言处理与机器学习")
        self.assertLess(report["code_unit_count"], report["unicode_scalar_count"])
        self.assertEqual(report["encoded_bytes"], report["code_unit_count"] * 4)
        self.assertIn("encoded_to_source_byte_ratio", report)
        self.assertTrue(report["round_trip_exact"])


    def test_decode_rejects_surrogate_fallback_codes(self):
        from adgi.natural_language_codec import RAW_UNICODE_BASE
        with self.assertRaisesRegex(ValueError, "invalid Unicode scalar"):
            self.codec.decode([RAW_UNICODE_BASE + 0xD800])

    def test_decode_accepts_maximum_unicode_scalar(self):
        from adgi.natural_language_codec import RAW_UNICODE_BASE
        code = RAW_UNICODE_BASE + 0x10FFFF
        self.assertEqual(self.codec.decode([code]), "\\U0010ffff")

    def test_rejects_non_scalar_surrogate_text(self):
        with self.assertRaisesRegex(ValueError, "surrogate"):
            self.codec.encode("bad\ud800text")


if __name__ == "__main__":
    unittest.main()
