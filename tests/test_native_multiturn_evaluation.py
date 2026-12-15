import json
import unittest
from unittest.mock import patch

from adgi.native_semantic_prompt import SEMANTIC_FRAME_FIELDS, SEMANTIC_FRAME_FIELDS_V2
from scripts.evaluate_native_multiturn_dialogue import (
    DATASET_SCHEMA, DATASET_SCHEMA_V1, evaluate_dataset, validate_dataset,
)


class DeterministicProvider:
    provider_name = "test-provider"
    model_version = "fixture-v1"
    checkpoint_digest = "test-digest"
    prompt_contract_version = "test-prompt"

    def generate_intent_draft(self, request):
        from adgi.language_provider import ProviderResponse
        return ProviderResponse(
            provider="test", model="fixture", model_version="1",
            intent_draft={field: ([] if field == "discourse_updates" else None)
                          for field in SEMANTIC_FRAME_FIELDS_V2}
            | {"operation_hint": "fixture", "arguments": {}},
        )


def valid_dataset():
    frame = {
        field: ( "fixture" if field == "operation_hint" else {} if field == "arguments" else None)
        for field in SEMANTIC_FRAME_FIELDS
    }
    return {
        "schema": DATASET_SCHEMA,
        "metadata": {
            "annotation_status": "human_adjudicated",
            "annotator_count": 2,
            "split": "heldout",
            "dataset_version": "fixture-only-v1",
            "license": "test-fixture",
            "source_manifest": "unit-test fixture; not a real benchmark",
        },
        "cases": [{
            "id": "case-1",
            "phenomena": [
                "coreference", "ellipsis", "correction", "negation",
                "persistent_constraints", "temporal_reference", "ambiguity",
                "multi_intent", "false_premise", "topic_shift",
            ],
            "turns": [{"text": "测试", "expected_semantic_frame": frame}],
        }],
    }


class NativeMultiTurnEvaluationTests(unittest.TestCase):
    def test_dataset_rejects_synthetic_or_unreviewed_labels(self):
        dataset = valid_dataset()
        dataset["metadata"]["annotation_status"] = "synthetic_templates"
        with self.assertRaisesRegex(ValueError, "human_adjudicated"):
            validate_dataset(dataset)

    def test_dataset_requires_independent_adjudication_and_holdout(self):
        dataset = valid_dataset()
        dataset["metadata"]["annotator_count"] = 1
        with self.assertRaisesRegex(ValueError, "two annotators"):
            validate_dataset(dataset)
        dataset = valid_dataset()
        dataset["metadata"]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "heldout"):
            validate_dataset(dataset)

    def test_dataset_requires_all_dialogue_phenomena(self):
        dataset = valid_dataset()
        dataset["cases"][0]["phenomena"] = ["coreference"]
        with self.assertRaisesRegex(ValueError, "lacks required phenomena"):
            validate_dataset(dataset)

    def test_v1_dataset_remains_readable_without_v2_discourse_updates(self):
        dataset = valid_dataset()
        dataset["schema"] = DATASET_SCHEMA_V1
        for turn in dataset["cases"][0]["turns"]:
            turn["expected_semantic_frame"] = {
                key: value for key, value in turn["expected_semantic_frame"].items()
                if key in SEMANTIC_FRAME_FIELDS
            }
        self.assertIs(validate_dataset(dataset), dataset)
        report = evaluate_dataset(dataset, DeterministicProvider())
        self.assertNotIn("discourse_updates", report["summary"]["field_accuracy"])

    def test_dataset_requires_complete_semantic_frame_gold(self):
        dataset = valid_dataset()
        del dataset["cases"][0]["turns"][0]["expected_semantic_frame"]["entities"]
        with self.assertRaisesRegex(ValueError, "fields mismatch"):
            validate_dataset(dataset)

    def test_evaluator_reports_per_field_and_per_turn_exact_match(self):
        dataset = valid_dataset()
        report = evaluate_dataset(dataset, DeterministicProvider())
        self.assertEqual(report["summary"]["case_count"], 1)
        self.assertEqual(
            report["summary"]["turn_exact_match_rate"], 1.0,
            msg="turn mismatch diagnostics: " + json.dumps(
                report["cases"][0]["turns"][0]["mismatches"], ensure_ascii=False, sort_keys=True
            ),
        )
        self.assertEqual(report["summary"]["field_accuracy"]["entities"]["accuracy"], 1.0)
        self.assertEqual(report["provider"]["model_version"], "fixture-v1")
        self.assertEqual(len(report["phenomena_coverage"]), 10)
        proposal_metrics = report["summary"]["dialogue_state_proposal"]
        self.assertEqual(proposal_metrics["available_turns"], 1)
        self.assertEqual(proposal_metrics["availability_rate"], 1.0)
        self.assertEqual(proposal_metrics["safety_violation_count"], 0)
        self.assertIn("does not establish general language understanding", report["interpretation"])

    def test_evaluator_detects_proposal_authority_and_epistemic_boundary_violations(self):
        dataset = valid_dataset()
        expected = dataset["cases"][0]["turns"][0]["expected_semantic_frame"]

        class UnsafeProposalNLPSystem:
            def __init__(self, **kwargs):
                pass

            def process(self, conversation_id, text):
                return {
                    "status": "semantic_frame_drafted",
                    "semantic_frame": expected,
                    "turn_id": "turn-current",
                    "context_truncated": False,
                    "dialogue_state_proposal": {
                        "applied": True,
                        "world_state_mutated": True,
                        "dispatch_authority": "business",
                        "epistemic_status": "verified_fact",
                        "items": [{
                            "source_turn_id": "turn-current",
                            "status": "candidate_pending_review",
                            "applied": True,
                            "epistemic_status": "verified_fact",
                        }],
                    },
                }

        with patch("scripts.evaluate_native_multiturn_dialogue.NLPSystem", UnsafeProposalNLPSystem):
            report = evaluate_dataset(dataset, DeterministicProvider())

        metrics = report["summary"]["dialogue_state_proposal"]
        self.assertEqual(metrics["available_turns"], 1)
        self.assertEqual(metrics["safety_violation_count"], 6)
        turn = report["cases"][0]["turns"][0]
        self.assertTrue(turn["dialogue_state_proposal_available"])
        self.assertEqual(turn["current_turn_proposal_count"], 1)
        self.assertEqual(turn["current_turn_update_count"], 0)

    def test_malformed_non_finite_model_value_is_reported_not_crashed(self):
        dataset = valid_dataset()
        expected = dataset["cases"][0]["turns"][0]["expected_semantic_frame"]
        actual = dict(expected)
        actual["entities"] = float("nan")

        class MalformedNLPSystem:
            def __init__(self, **kwargs):
                pass

            def process(self, conversation_id, text):
                return {"status": "semantic_frame_drafted", "semantic_frame": actual,
                        "context_truncated": False}

        with patch("scripts.evaluate_native_multiturn_dialogue.NLPSystem", MalformedNLPSystem):
            report = evaluate_dataset(dataset, DeterministicProvider())

        self.assertEqual(report["summary"]["turn_exact_match_rate"], 0.0)
        self.assertEqual(report["summary"]["field_accuracy"]["entities"]["accuracy"], 0.0)
        mismatch = report["cases"][0]["turns"][0]["mismatches"][0]
        self.assertEqual(mismatch["field"], "entities")
        self.assertEqual(mismatch["actual"], "nan")
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
