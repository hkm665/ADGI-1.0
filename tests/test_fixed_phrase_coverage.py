import unittest

from scripts.analyze_fixed_phrase_coverage import analyze


class FixedPhraseCoverageTests(unittest.TestCase):
    def payload(self):
        return {
            "training": [
                {"text": "经理审批 经理审批 经理审批"},
                {"text": "总监审批 总监审批"},
                {"text": "财务审批"},
            ],
            "holdout": [
                {"text": "经理审批"},
                {"text": "法务审批"},
                {"text": "金额超过1500元则需要审批"},
            ],
            "candidates": [
                {"surface": "经理审批", "family_id": "approval_role"},
                {"surface": "总监审批", "family_id": "approval_role"},
                {"surface": "财务审批", "family_id": "approval_role"},
                {"surface": "审批", "family_id": "approval_action"},
            ],
            "family_completeness": {
                "approval_role": True,
                "approval_action": True,
            },
        }

    def test_frequency_ratio_threshold_controls_family_admission(self):
        report = analyze(self.payload(), thresholds=(0.0, 0.6, 0.8, 1.0))
        by_threshold = {row["family_frequency_ratio_threshold"]: row
                        for row in report["threshold_results"]}
        # 经理审批 frequency 3 is the family maximum; 总监审批 frequency 2
        # clears 0.6; 财务审批 frequency 1 does not.
        self.assertEqual(by_threshold[0.6]["admitted_phrase_count"], 3)
        self.assertEqual(by_threshold[0.8]["admitted_phrase_count"], 2)
        self.assertEqual(by_threshold[1.0]["admitted_phrase_count"], 2)

    def test_holdout_values_fallback_and_exact_coverage_metrics(self):
        report = analyze(self.payload(), thresholds=(1.0,), codeword_bytes=2)
        row = report["threshold_results"][0]
        # Generic "审批" matches inside unseen "法务审批" and the rule sentence.
        self.assertEqual(row["fixed_phrase_hits"], 3)
        self.assertEqual(
            row["fixed_phrase_covered_source_bytes"] + row["fallback_bytes"],
            row["holdout_source_bytes"],
        )
        self.assertGreater(row["fallback_bytes"], 0)
        self.assertGreater(row["fixed_phrase_coverage"], 0)
        self.assertLess(row["fixed_phrase_coverage"], 1)
        self.assertGreater(row["encoded_stream_bytes_excluding_dictionary"], 0)

    def test_holdout_never_changes_training_frequency_or_admission(self):
        first = analyze(self.payload(), thresholds=(0.6,))
        changed = self.payload()
        changed["holdout"].append({"text": "总监审批 " * 100})
        second = analyze(changed, thresholds=(0.6,))
        self.assertEqual(
            first["threshold_results"][0]["admitted_phrase_count"],
            second["threshold_results"][0]["admitted_phrase_count"],
        )

    def test_multiword_fixed_phrase_is_supported(self):
        payload = {
            "training": [{"text": "入职 审批 流程 入职 审批 流程"}],
            "holdout": [{"text": "入职 审批 流程"}],
            "candidates": [{"surface": "入职 审批 流程", "family_id": "onboarding"}],
            "family_completeness": {"onboarding": True},
        }
        row = analyze(payload, thresholds=(1.0,))["threshold_results"][0]
        self.assertEqual(row["fixed_phrase_hits"], 1)
        self.assertEqual(row["fallback_bytes"], 0)

    def test_unicode_word_boundary_prevents_embedded_english_matches(self):
        payload = {
            "training": [{"text": "manager approval manager approval xmanager approvalworkflow"}],
            "holdout": [{"text": "xmanager approvalworkflow manager approval"}],
            "candidates": [{
                "surface": "manager approval",
                "family_id": "approval",
                "match_policy": "unicode_word_boundary",
            }],
            "family_completeness": {"approval": True},
        }
        row = analyze(payload, thresholds=(1.0,))["threshold_results"][0]
        self.assertEqual(row["fixed_phrase_hits"], 1)
        self.assertGreater(row["fallback_bytes"], 0)

    def test_unicode_word_boundary_treats_combining_marks_as_word_continuations(self):
        # The decomposed accent is category Mn, so "cafe" must not match its
        # prefix. The standalone ASCII occurrence remains a valid match.
        payload = {
            "training": [{"text": "cafe cafe\u0301"}],
            "holdout": [{"text": "cafe\u0301 cafe"}],
            "candidates": [{
                "surface": "cafe",
                "family_id": "cafe",
                "match_policy": "unicode_word_boundary",
            }],
            "family_completeness": {"cafe": True},
        }
        row = analyze(payload, thresholds=(1.0,))["threshold_results"][0]
        self.assertEqual(row["fixed_phrase_hits"], 1)
        self.assertEqual(row["fixed_phrase_covered_source_bytes"], len("cafe".encode("utf-8")))

    def test_invalid_match_policy_fails_closed(self):
        payload = self.payload()
        payload["candidates"][0]["match_policy"] = ["substring"]
        with self.assertRaises(ValueError):
            analyze(payload)

    def test_incomplete_family_declaration_fails_closed(self):
        payload = self.payload()
        payload["family_completeness"]["approval_role"] = False
        with self.assertRaises(ValueError):
            analyze(payload)

    def test_fixed_width_capacity_and_reserved_slots_are_enforced(self):
        payload = {
            "training": [{"text": "甲乙 丙丁"}],
            "holdout": [{"text": "甲乙 丙丁"}],
            "candidates": [
                {"surface": "甲乙", "family_id": "f"},
                {"surface": "丙丁", "family_id": "f"},
            ],
            "family_completeness": {"f": True},
            "reserved_codewords": 65535,
        }
        with self.assertRaisesRegex(ValueError, "only 1 codewords"):
            analyze(payload, codeword_bytes=2, thresholds=(0.0,))
        payload["reserved_codewords"] = 65534
        row = analyze(payload, codeword_bytes=2, thresholds=(0.0,))["threshold_results"][0]
        self.assertEqual(row["usable_codeword_capacity"], 2)

    def test_invalid_family_and_codeword_width_rejected(self):
        payload = self.payload()
        payload["candidates"][0]["family_id"] = ""
        with self.assertRaises(ValueError):
            analyze(payload)
        with self.assertRaises(ValueError):
            analyze(self.payload(), codeword_bytes=0)
        with self.assertRaisesRegex(ValueError, "1 through 8"):
            analyze(self.payload(), codeword_bytes=9)


if __name__ == "__main__":
    unittest.main()
