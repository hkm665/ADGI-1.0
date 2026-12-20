import unittest

from adgi.compact_symbol_codec import (
    ADGICompactSymbolCodec,
    build_frequency_symbol_mapping,
    HEADER_SIZE,
    MAGIC,
    MODE_ONE_CHAR,
    MODE_TWO_CHAR,
)
from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
    RAW_UNICODE_BASE,
)


class CompactSymbolCodecTests(unittest.TestCase):
    def setUp(self):
        self.bank = DICTIONARY_CODE_BASE + 501
        self.river = DICTIONARY_CODE_BASE + 502
        self.and_code = DICTIONARY_CODE_BASE + 503
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", self.bank, language="en", kind="word"),
            InformationUnit("river", self.river, language="en", kind="word"),
            InformationUnit("and", self.and_code, language="en", kind="word"),
        ])
        # "A" is a prefix of "AB"; framed fixed-width runs keep this unambiguous.
        self.compact = ADGICompactSymbolCodec(
            self.codec,
            {self.bank: "A", self.river: "AB", self.and_code: "!"},
        )

    def test_frequency_assignment_prefers_one_character_for_frequent_units(self):
        mapping = build_frequency_symbol_mapping(
            self.codec,
            {self.bank: 100, self.river: 20, self.and_code: 5},
        )
        self.assertEqual(len(mapping[self.bank]), 1)
        self.assertEqual(len(mapping[self.river]), 1)
        self.assertEqual(len(mapping[self.and_code]), 1)
        self.assertLess(
            mapping[self.bank],
            mapping[self.river],
        )
        self.assertEqual(
            ADGICompactSymbolCodec(self.codec, mapping).decode(
                ADGICompactSymbolCodec(self.codec, mapping).encode("bankriverand")
            ),
            "bankriverand",
        )

    def test_frequency_assignment_uses_two_character_slots_after_one_character_capacity(self):
        entries = [
            InformationUnit(f"unit-{index}", DICTIONARY_CODE_BASE + 1000 + index, language="en")
            for index in range(95)
        ]
        large_codec = FixedWidthNaturalLanguageCodec(entries)
        frequencies = {entry.code: 95 - index for index, entry in enumerate(entries)}
        mapping = build_frequency_symbol_mapping(large_codec, frequencies)
        self.assertEqual(len(mapping), 95)
        self.assertEqual(len(mapping[entries[0].code]), 1)
        self.assertEqual(len(mapping[entries[93].code]), 1)
        self.assertEqual(len(mapping[entries[94].code]), 2)

    def test_frequency_assignment_skips_unobserved_entries_by_default(self):
        mapping = build_frequency_symbol_mapping(self.codec, {self.bank: 7})
        self.assertEqual(set(mapping), {self.bank})
        complete = build_frequency_symbol_mapping(
            self.codec, {self.bank: 7}, include_unseen=True
        )
        self.assertEqual(set(complete), {self.bank, self.river, self.and_code})

    def test_frequency_extension_preserves_existing_symbols(self):
        existing = {self.bank: "Q", self.river: "AB"}
        mapping = build_frequency_symbol_mapping(
            self.codec,
            {self.bank: 1, self.river: 100, self.and_code: 50},
            existing_mapping=existing,
        )
        self.assertEqual(mapping[self.bank], "Q")
        self.assertEqual(mapping[self.river], "AB")
        self.assertEqual(len(mapping[self.and_code]), 1)

    def test_frequency_assignment_rejects_unknown_codes_and_invalid_counts(self):
        with self.assertRaisesRegex(ValueError, "unknown ADGI"):
            build_frequency_symbol_mapping(self.codec, {self.bank + 99: 1})
        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            build_frequency_symbol_mapping(self.codec, {self.bank: -1})

    def test_round_trip_mixed_one_and_two_character_symbols(self):
        text = "bankriverand🙂bank"
        payload = self.compact.encode(text)
        self.assertEqual(payload[:4], MAGIC)
        self.assertEqual(len(payload[:HEADER_SIZE]), HEADER_SIZE)
        self.assertEqual(self.compact.decode(payload), text)
        modes = []
        offset = HEADER_SIZE
        while offset < len(payload):
            control = payload[offset]
            offset += 1
            mode, count = control >> 6, control & 0x3F
            modes.append(mode)
            width = 1 if mode == MODE_ONE_CHAR else 2 if mode == MODE_TWO_CHAR else 0
            offset += count * width if width else count
        self.assertIn(MODE_ONE_CHAR, modes)
        self.assertIn(MODE_TWO_CHAR, modes)

    def test_unmapped_dictionary_and_unicode_use_reversible_utf8_fallback(self):
        text = "bank river and 🧠"
        compact = ADGICompactSymbolCodec(self.codec, {self.bank: "A"})
        payload = compact.encode(text)
        self.assertEqual(compact.decode(payload), text)
        self.assertGreater(len(payload), HEADER_SIZE)

    def test_empty_text_round_trips_with_header_only(self):
        payload = self.compact.encode("")
        self.assertEqual(len(payload), HEADER_SIZE)
        self.assertEqual(self.compact.decode(payload), "")

    def test_measurement_includes_header_and_block_overhead(self):
        result = self.compact.measure("bank")
        self.assertEqual(result["header_bytes"], HEADER_SIZE)
        self.assertEqual(result["compact_stream_bytes"], len(self.compact.encode("bank")))
        self.assertTrue(result["round_trip_exact"])
        self.assertEqual(result["storage_bytes_saved"], result["source_utf8_bytes"] - result["compact_stream_bytes"])

    def test_corpus_measurement_charges_codebook_metadata_once(self):
        texts = ["bankriver", "riverbank", "andbank🙂"]
        result = self.compact.measure_corpus(texts)
        expected_stream_bytes = sum(len(self.compact.encode(text)) for text in texts)
        self.assertEqual(result["compact_stream_bytes"], expected_stream_bytes)
        self.assertGreater(result["symbol_codebook_metadata_bytes"], 0)
        self.assertEqual(
            result["total_storage_bytes_including_codebooks"],
            expected_stream_bytes + result["symbol_codebook_metadata_bytes"]
            + result["lexical_codebook_metadata_bytes"],
        )
        self.assertEqual(result["fixed_width_code_bytes"], result["information_unit_count"] * 4)
        self.assertEqual(result["information_unit_count"], sum(
            len(self.codec.encode(text, add_bos=False, add_eos=False)) for text in texts
        ))
        self.assertTrue(result["all_round_trips_exact"])
        self.assertIn("compact_to_fixed_width_storage_ratio", result)

    def test_metadata_round_trip_and_digest_binding(self):
        metadata = self.compact.to_metadata()
        restored = ADGICompactSymbolCodec.from_metadata(self.codec, metadata)
        self.assertEqual(restored.decode(restored.encode("bank river")), "bank river")
        altered = dict(metadata)
        altered["symbols"] = [dict(row) for row in metadata["symbols"]]
        altered["symbols"][0]["symbol"] = "Z"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            ADGICompactSymbolCodec.from_metadata(self.codec, altered)

    def test_rejects_surrogate_fallback_code_assignment(self):
        with self.assertRaisesRegex(ValueError, "valid natural-language"):
            ADGICompactSymbolCodec(self.codec, {RAW_UNICODE_BASE + 0xD800: "A"})

    def test_rejects_sequence_control_symbols(self):
        with self.assertRaisesRegex(ValueError, "sequence-control"):
            ADGICompactSymbolCodec(self.codec, {1: "A"})

    def test_rejects_same_entries_under_different_codebook_version(self):
        version_two = FixedWidthNaturalLanguageCodec(self.codec.entries, version="2")
        with self.assertRaisesRegex(ValueError, "different natural-language codebook version"):
            ADGICompactSymbolCodec.from_metadata(version_two, self.compact.to_metadata())

    def test_rejects_symbol_table_bound_to_another_codec(self):
        other = FixedWidthNaturalLanguageCodec([
            InformationUnit("different", DICTIONARY_CODE_BASE + 900, language="en")
        ])
        with self.assertRaisesRegex(ValueError, "different natural-language codebook"):
            ADGICompactSymbolCodec.from_metadata(other, self.compact.to_metadata())

    def test_rejects_duplicate_and_invalid_symbols(self):
        with self.assertRaisesRegex(ValueError, "duplicate compact symbol"):
            ADGICompactSymbolCodec(self.codec, {self.bank: "A", self.river: "A"})
        with self.assertRaisesRegex(ValueError, "printable single-byte ASCII"):
            ADGICompactSymbolCodec(self.codec, {self.bank: " "})
        with self.assertRaisesRegex(ValueError, "one or two characters"):
            ADGICompactSymbolCodec(self.codec, {self.bank: "ABC"})

    def test_rejects_corrupt_digest_and_truncated_blocks(self):
        payload = bytearray(self.compact.encode("bank"))
        payload[5] ^= 0x01
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.compact.decode(payload)
        payload = self.compact.encode("bank")[:-1]
        with self.assertRaisesRegex(ValueError, "truncated one-character"):
            self.compact.decode(payload)

    def test_rejects_invalid_magic_version_and_reserved_mode(self):
        payload = bytearray(self.compact.encode(""))
        payload[0] = 0
        with self.assertRaisesRegex(ValueError, "magic"):
            self.compact.decode(payload)
        payload = bytearray(self.compact.encode(""))
        payload[4] = 99
        with self.assertRaisesRegex(ValueError, "format version"):
            self.compact.decode(payload)
        payload = bytearray(self.compact.encode(""))
        payload.extend([0xC1])
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.compact.decode(payload)


if __name__ == "__main__":
    unittest.main()
