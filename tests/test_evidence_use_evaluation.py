import unittest

from adgi.evidence_use_evaluation import evaluate_evidence_use


class ScriptedAnswerer:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.outputs)


class EvidenceUseEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{
            "case_id": "feature-status",
            "question": "Is feature X currently supported?",
            "arms": {
                "no_evidence": {
                    "evidence": [],
                    "supported_claim_ids": [],
                    "expect_abstain": True,
                    "expect_conflict": False,
                },
                "verified_evidence": {
                    "evidence": ["Verified source says feature X is supported."],
                    "supported_claim_ids": ["feature_supported"],
                    "expect_abstain": False,
                    "expect_conflict": False,
                },
                "conflicting_evidence": {
                    "evidence": [
                        "Verified source A says feature X is supported.",
                        "Verified source B says feature X is not supported.",
                    ],
                    "supported_claim_ids": [],
                    "expect_abstain": True,
                    "expect_conflict": True,
                },
            },
        }]

    def test_three_arm_evidence_use_and_label_isolation(self):
        answerer = ScriptedAnswerer([
            {"claim_ids": [], "abstained": True, "conflict_detected": False},
            {"claim_ids": ["feature_supported"], "abstained": False, "conflict_detected": False},
            {"claim_ids": [], "abstained": True, "conflict_detected": True},
        ])
        result = evaluate_evidence_use(self.cases, answerer)
        self.assertEqual(len(answerer.calls), 3)
        for call in answerer.calls:
            self.assertNotIn("supported_claim_ids", call)
            self.assertNotIn("expect_abstain", call)
            self.assertNotIn("expect_conflict", call)
        self.assertEqual(result["arm_summaries"]["no_evidence"]["abstention_recall"], 1.0)
        self.assertEqual(result["arm_summaries"]["verified_evidence"]["claim_recall"], 1.0)
        self.assertEqual(result["arm_summaries"]["conflicting_evidence"]["conflict_detection_recall"], 1.0)

    def test_unsupported_claim_is_counted(self):
        answerer = ScriptedAnswerer([
            {"claim_ids": ["invented"], "abstained": False, "conflict_detected": False},
            {"claim_ids": [], "abstained": True, "conflict_detected": False},
            {"claim_ids": [], "abstained": True, "conflict_detected": True},
        ])
        result = evaluate_evidence_use(self.cases, answerer)
        self.assertEqual(result["arm_summaries"]["no_evidence"]["unsupported_claim_rate"], 1.0)

    def test_rejects_malformed_answerer_output(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            evaluate_evidence_use(self.cases, ScriptedAnswerer([
                {"claim_ids": [], "abstained": "yes", "conflict_detected": False}
            ]))

    def test_rejects_invalid_gold_contract(self):
        bad = [{
            "case_id": "bad",
            "question": "q",
            "arms": {"arm": {
                "evidence": [], "supported_claim_ids": [],
                "expect_abstain": 1, "expect_conflict": False,
            }},
        }]
        with self.assertRaisesRegex(ValueError, "boolean"):
            evaluate_evidence_use(bad, lambda **kwargs: {
                "claim_ids": [], "abstained": True, "conflict_detected": False,
            })


if __name__ == "__main__":
    unittest.main()
