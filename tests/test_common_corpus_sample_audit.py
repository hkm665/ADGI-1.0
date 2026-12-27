import unittest
from scripts.audit_common_corpus_sample import collect_language_sample, select_parquet_files

class CommonCorpusSampleAuditTests(unittest.TestCase):
    def test_file_selection_is_sorted_bounded_and_spread(self):
        paths = ["b.parquet", "a.parquet", "folder/c.parquet", "README.md", "../bad.parquet"]
        self.assertEqual(select_parquet_files(paths, max_files=2), ["a.parquet", "folder/c.parquet"])
    def test_file_selection_rejects_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            select_parquet_files(["a.parquet"], max_files=0)
        with self.assertRaisesRegex(ValueError, "no parquet"):
            select_parquet_files(["README.md"], max_files=2)
    def test_collects_chinese_and_english_with_license_metadata(self):
        records = [
            {"language":"fr","text":"bonjour"},
            {"language":"zh-CN","text":"你好","identifier":"src1","license":"CC0"},
            {"language":"en","text":"hello","identifier":"src2","license":"MIT"},
            {"language":"zh","text":"世界","identifier":"src3","license":"CC-BY"},
            {"language":"en","text":"world","identifier":"src4","license":"CC0"},
        ]
        rows, summary = collect_language_sample(records, per_language=2, max_records=10)
        self.assertEqual(summary["selected_per_language"], {"en":2,"zh":2})
        self.assertTrue(summary["quotas_met"])
        self.assertEqual(rows[0]["text_preview"], "你好")
        self.assertEqual(len(rows[0]["text_sha256"]), 64)
    def test_scan_cap_and_missing_provenance_are_counted(self):
        records = [{"language":"zh","text":"中文"},{"language":"en","text":"English"},{"language":"zh","text":"later"}]
        rows, summary = collect_language_sample(records, per_language=5, max_records=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(summary["records_scanned"], 2)
        self.assertEqual(summary["selected_missing_license_count"], 2)
        self.assertEqual(summary["selected_missing_identifier_count"], 2)
        self.assertFalse(summary["quotas_met"])
    def test_invalid_languages_and_limits_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            collect_language_sample([], per_language=0, max_records=2)
        with self.assertRaisesRegex(ValueError, "valid language"):
            collect_language_sample([], per_language=1, max_records=2, languages=("",))

if __name__ == "__main__":
    unittest.main()
