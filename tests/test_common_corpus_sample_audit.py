import unittest
from scripts.audit_common_corpus_sample import annotate_text_quality, collect_language_sample, select_parquet_files

class CommonCorpusSampleAuditTests(unittest.TestCase):
    def test_file_selection_is_sorted_bounded_and_spread(self):
        paths = ["b.parquet", "a.parquet", "folder/c.parquet", "z.parquet", "README.md", "../bad.parquet"]
        self.assertEqual(select_parquet_files(paths, max_files=2), ["a.parquet", "folder/c.parquet"])
    def test_file_selection_rejects_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            select_parquet_files(["a.parquet"], max_files=0)
        with self.assertRaisesRegex(ValueError, "no parquet"):
            select_parquet_files(["README.md"], max_files=2)
    def test_collects_chinese_and_english_with_license_metadata(self):
        records = [
            {"language":"fr","text":"bonjour"},
            {"language":"zh-CN","text":"你好","identifier":"src1","license":"CC0","token_count":12},
            {"language":"English","text":"hello","identifier":"src2","license":"MIT","token_count":8},
            {"language":"zh","text":"世界","identifier":"src3","license":"CC-BY","token_count":6},
            {"language":"English","text":"world","identifier":"src4","license":"CC0","token_count":10},
        ]
        rows, summary = collect_language_sample(records, per_language=2, max_records=10)
        self.assertEqual(summary["selected_per_language"], {"en":2,"zh":2})
        self.assertTrue(summary["quotas_met"])
        self.assertIn("你好", [row["text_preview"] for row in rows])
        self.assertEqual(len(rows[0]["text_sha256"]), 64)
        self.assertEqual(summary["selected_token_counts"]["zh"]["known_token_count_sum"], 18)
        self.assertEqual(summary["candidate_collection_counts"]["zh"]["MISSING"], 2)
        self.assertEqual(summary["candidate_token_counts"]["zh"]["known_token_count_sum"], 18)
        self.assertEqual(summary["candidate_collection_token_counts"]["zh"]["MISSING"]["known_token_count_sum"], 18)
        self.assertEqual(summary["sampling_method"], "deterministic_reservoir")
    def test_english_only_sample_excludes_chinese(self):
        records = [{"language":"zh","text":"中文"},{"language":"English","text":"English"}]
        rows, summary = collect_language_sample(records, per_language=1, max_records=2, languages=("en",))
        self.assertEqual([row["language"] for row in rows], ["en"])
        self.assertEqual(summary["selected_per_language"], {"en":1})

    def test_scan_cap_and_missing_provenance_are_counted(self):
        records = [{"language":"zh","text":"中文"},{"language":"en","text":"English"},{"language":"zh","text":"later"}]
        rows, summary = collect_language_sample(records, per_language=5, max_records=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(summary["records_scanned"], 2)
        self.assertEqual(summary["selected_missing_license_count"], 2)
        self.assertEqual(summary["selected_missing_identifier_count"], 2)
        self.assertFalse(summary["quotas_met"])
    def test_reservoir_sample_is_deterministic_and_scans_full_cap(self):
        records = [{"language":"zh","text":str(i),"identifier":str(i)} for i in range(20)]
        first, summary = collect_language_sample(records, per_language=3, max_records=20, seed=9)
        second, _ = collect_language_sample(records, per_language=3, max_records=20, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(summary["records_scanned"], 20)
        self.assertEqual(summary["candidate_records_per_language"]["zh"], 20)
        self.assertEqual(summary["candidate_collection_counts"]["zh"]["MISSING"], 20)
        self.assertEqual(summary["candidate_token_counts"]["zh"]["records_with_token_count"], 0)

    def test_invalid_languages_and_limits_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            collect_language_sample([], per_language=0, max_records=2)
        with self.assertRaisesRegex(ValueError, "valid language"):
            collect_language_sample([], per_language=1, max_records=2, languages=("",))


    def test_per_collection_reservoir_covers_each_source_deterministically(self):
        records = [
            {"language":"en","text":f"{source}-{i}","collection":source,"token_count":i+1}
            for source in ("books", "qa", "patents") for i in range(12)
        ]
        first, summary = collect_language_sample(
            records, per_language=2, max_records=100, languages=("en",),
            seed=17, per_collection=3)
        second, _ = collect_language_sample(
            records, per_language=2, max_records=100, languages=("en",),
            seed=17, per_collection=3)
        self.assertEqual(first, second)
        self.assertEqual(summary["selected_collection_sample_counts"]["en"],
                         {"books":3, "patents":3, "qa":3})
        self.assertTrue(all(summary["selected_collection_counts"]["en"][name] >= 3
                            for name in ("books", "patents", "qa")))
        self.assertEqual(summary["per_collection_target"], 3)

    def test_per_collection_rejects_negative_quota(self):
        with self.assertRaisesRegex(ValueError, "per_collection"):
            collect_language_sample([], per_language=1, max_records=1,
                                    languages=("en",), per_collection=-1)


    def test_text_level_language_detection_flags_metadata_mismatch(self):
        records = [
            {"language":"en","text":"This is a sufficiently long English paragraph about ordinary language. " * 4,
             "collection":"english"},
            {"language":"en","text":"Dies ist ein ausreichend langer deutscher Beispielsatz. " * 5,
             "collection":"mixed"},
            {"language":"en","text":"short","collection":"short"},
        ]
        def fake_classifier(text):
            return ("de", -10.0) if text.startswith("Dies") else ("en", -5.0)
        rows, summary = collect_language_sample(
            records, per_language=5, max_records=10, languages=("en",),
            language_classifier=fake_classifier)
        self.assertEqual(summary["selected_language_detection"]["status"], "COMPLETED")
        self.assertEqual(summary["selected_language_detection"]["metadata_language_mismatch_count"], 1)
        self.assertEqual(summary["selected_language_detection"]["too_short_count"], 1)
        by_collection = {row["collection"]: row for row in rows}
        self.assertEqual(by_collection["mixed"]["detected_language"], "de")
        self.assertEqual(by_collection["short"]["detected_language"], "too_short")
        self.assertIsNone(by_collection["short"]["language_detection_score"])
        source_stats = summary["selected_collection_language_detection"]["en"]
        self.assertEqual(source_stats["english"]["detected_english"], 1)
        self.assertEqual(source_stats["mixed"]["detected_non_english"], 1)
        self.assertEqual(source_stats["short"]["too_short"], 1)

    def test_text_quality_signals_are_review_only_and_flag_obvious_corruption(self):
        rows = [
            {"text_preview": "Readable English prose. " * 8},
            {"text_preview": "1234567890 " * 20},
            {"text_preview": "Broken\ufffdtext " * 10},
            {"text_preview": "tiny"},
        ]
        summary = annotate_text_quality(rows)
        self.assertTrue(all(row["text_quality"]["review_only"] for row in rows))
        self.assertIn("high_numeric_density", rows[1]["text_quality"]["flags"])
        self.assertIn("replacement_characters", rows[2]["text_quality"]["flags"])
        self.assertIn("too_short", rows[3]["text_quality"]["flags"])
        self.assertEqual(summary["flagged_row_counts"]["replacement_characters"], 1)
        self.assertEqual(summary["flagged_row_counts"]["too_short"], 1)


    def test_duplicate_and_pii_triage_is_review_only_and_never_emits_matches(self):
        from scripts.audit_common_corpus_sample import annotate_duplicate_and_pii
        repeated = " ".join(f"token{i}" for i in range(100))
        rows = [
            {"collection": "dockets", "text_preview": repeated + " Contact person@example.org or 212-555-0198. SSN 123-45-6789."},
            {"collection": "books", "text_preview": "  " + repeated.lower().replace("  ", " ") + " "},
            {"collection": "books", "text_preview": repeated + " extra"},
            {"collection": "books", "text_preview": repeated.lower()},
        ]
        result = annotate_duplicate_and_pii(rows)
        self.assertTrue(result["review_only"])
        self.assertEqual(result["exact_duplicate_cluster_count"], 1)
        self.assertEqual(result["exact_duplicate_excess_row_count"], 1)
        self.assertGreaterEqual(result["near_duplicate_pair_count"], 1)
        self.assertEqual(result["pii_pattern_match_counts"]["email"], 1)
        self.assertEqual(result["pii_pattern_match_counts"]["us_ssn_pattern"], 1)
        self.assertEqual(result["pii_pattern_match_counts"]["us_phone_pattern"], 1)
        self.assertTrue(rows[0]["privacy_triage"]["requires_manual_review"])
        serialized = str(result) + str(rows)
        self.assertNotIn("person@example.org", serialized)
        self.assertNotIn("123-45-6789", serialized)
        self.assertNotIn("212-555-0198", serialized)


    def test_collect_language_sample_applies_privacy_redaction_before_export(self):
        body = ("This is a sufficiently long English paragraph for a bounded corpus review. " * 5
                + " Contact person@example.org.")
        rows, summary = collect_language_sample(
            [{"language": "en", "text": body, "collection": "dockets"}],
            per_language=1, max_records=2, languages=("en",),
            language_classifier=lambda text: ("en", -1.0))
        self.assertNotIn("person@example.org", rows[0]["text_preview"])
        self.assertIn("[REDACTED_EMAIL]", rows[0]["text_preview"])
        self.assertTrue(rows[0]["privacy_triage"]["preview_redacted"])
        self.assertEqual(
            summary["selected_duplicate_privacy_triage"]["pii_pattern_match_counts"]["email"], 1)

    def test_export_redacts_phone_patterns_without_redacting_numeric_identifiers(self):
        body = ("This is a sufficiently long English paragraph for a bounded corpus review. " * 5
                + " Call +1 (415) 555-0136. DOI 10.1681/ASN.2004080689; docket 4689015297.")
        rows, summary = collect_language_sample(
            [{"language": "en", "text": body, "collection": "test"}],
            per_language=1, max_records=2, languages=("en",),
            language_classifier=lambda text: ("en", -1.0))
        preview = rows[0]["text_preview"]
        self.assertNotIn("+1 (415) 555-0136", preview)
        self.assertIn("[REDACTED_US_PHONE]", preview)
        self.assertIn("10.1681/ASN.2004080689", preview)
        self.assertIn("4689015297", preview)
        self.assertEqual(
            summary["selected_duplicate_privacy_triage"]["pii_pattern_match_counts"]["us_phone_pattern"], 1)

    def test_duplicate_and_pii_triage_handles_empty_sample(self):
        from scripts.audit_common_corpus_sample import annotate_duplicate_and_pii
        result = annotate_duplicate_and_pii([])
        self.assertEqual(result["exact_duplicate_cluster_count"], 0)
        self.assertEqual(result["near_duplicate_pair_count"], 0)
        self.assertEqual(result["pii_pattern_match_counts"]["email"], 0)

if __name__ == "__main__":
    unittest.main()
