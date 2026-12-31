import unittest

from scripts.verify_native_language_exposure import verify_language_exposure_report


def make_report(ratio=1.0):
    exposure = {
        "sampler": "token_balanced",
        "expected_zh_en_target_token_balance": True,
        "language_exposure_measurement": "per_token_utf8_byte_attribution_v1",
        "zh_en_actual_token_contribution_balance_ratio": ratio,
        "sampled_actual_language_token_contributions": {
            "zh": 1000.0 * ratio, "en": 1000.0, "other": 20.0,
        },
        "samples_drawn": 40,
        "dataset_block_count_by_language": {"en": 30, "zh": 10},
        "sampled_unique_block_count_by_language": {"en": 30, "zh": 10},
        "sampled_target_tokens_by_block_label_proxy": {"en": 3000, "zh": 2990},
    }
    return {
        "status": "training_completed",
        "completed_epochs": 2,
        "corpus": {"language_sampling": "token_balanced"},
        "history": [
            {"epoch": 1, "data_exposure": exposure},
            {"epoch": 2, "data_exposure": exposure},
        ],
    }


class NativeLanguageExposureVerifierTests(unittest.TestCase):
    def test_accepts_balanced_full_coverage_for_every_epoch(self):
        result = verify_language_exposure_report(make_report())
        self.assertEqual(result["status"], "bilingual_exposure_verified")
        self.assertEqual(result["completed_epochs"], 2)
        self.assertEqual(len(result["epochs"]), 2)

    def test_rejects_unbalanced_realized_target_tokens(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            verify_language_exposure_report(make_report(ratio=0.10))

    def test_rejects_legacy_majority_label_proxy_even_if_ratio_is_balanced(self):
        report = make_report()
        exposure = report["history"][0]["data_exposure"]
        exposure.pop("language_exposure_measurement")
        with self.assertRaisesRegex(ValueError, "proxy-only"):
            verify_language_exposure_report(report)

    def test_rejects_declared_ratio_that_disagrees_with_actual_contributions(self):
        report = make_report()
        report["history"][0]["data_exposure"]["zh_en_actual_token_contribution_balance_ratio"] = 0.5
        with self.assertRaisesRegex(ValueError, "does not match"):
            verify_language_exposure_report(report)

    def test_rejects_missing_epoch_exposure(self):
        report = make_report()
        del report["history"][1]["data_exposure"]
        with self.assertRaisesRegex(ValueError, "missing realized data_exposure"):
            verify_language_exposure_report(report)

    def test_rejects_incomplete_unique_block_coverage(self):
        report = make_report()
        report["history"][0]["data_exposure"]["sampled_unique_block_count_by_language"]["zh"] = 9
        with self.assertRaisesRegex(ValueError, "every unique zh block"):
            verify_language_exposure_report(report)

    def test_rejects_wrong_sampling_contract(self):
        report = make_report()
        report["corpus"]["language_sampling"] = "none"
        with self.assertRaisesRegex(ValueError, "does not declare token_balanced"):
            verify_language_exposure_report(report)

    def test_rejects_incomplete_epoch_history(self):
        report = make_report()
        report["history"].pop()
        with self.assertRaisesRegex(ValueError, "does not cover every completed epoch"):
            verify_language_exposure_report(report)


if __name__ == "__main__":
    unittest.main()
