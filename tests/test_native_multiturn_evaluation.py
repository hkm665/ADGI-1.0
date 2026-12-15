import json
import unittest
from unittest.mock import patch

from adgi.native_semantic_prompt import SEMANTIC_FRAME_FIELDS, SEMANTIC_FRAME_FIELDS_V2
from scripts.evaluate_native_multiturn_dialogue import (
    DATASET_SCHEMA_V1, DATASET_SCHEMA_V2, DATASET_SCHEMA_V3, evaluate_dataset, validate_dataset,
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
        "schema": DATASET_SCHEMA_V2,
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



class DialogueTransitionProvider:
    provider_name = "transition-fixture"
    model_version = "transition-fixture-v1"
    checkpoint_digest = "fixture-checkpoint"
    prompt_contract_version = "test-prompt-v2"

    def __init__(self):
        self.requests = []

    def generate_intent_draft(self, request):
        from adgi.language_provider import ProviderResponse
        self.requests.append(request)
        correction = "更正" in request.text
        updates = []
        if correction:
            prior_user_turns = [
                item for item in request.context.get("recent_turns", [])
                if item.get("role") == "user" and item.get("source") == "user_input"
            ]
            updates = [{
                "update_type": "correct",
                "status": "resolved",
                "target_turn_id": prior_user_turns[0]["turn_id"],
                "target_field": "department",
                "previous_value": "销售部",
                "new_value": "市场部",
                "scope": "current_department",
            }]
        draft = {
            "operation_hint": "correct_department" if correction else "state_department",
            "user_goal": "correct_department" if correction else "state_department",
            "arguments": {},
            "speech_act": "correction" if correction else "assertion",
            "entities": [],
            "relations": [],
            "constraints": [],
            "temporal_context": [],
            "coreferences": [],
            "ambiguities": [],
            "clarification_questions": [],
            "discourse_updates": updates,
        }
        return ProviderResponse(
            provider="test", model="fixture", model_version="1",
            intent_draft=draft,
        )



class ConflictLatchProvider(DialogueTransitionProvider):
    def generate_intent_draft(self, request):
        from adgi.language_provider import ProviderResponse
        self.requests.append(request)
        prior_user_turns = [
            item for item in request.context.get("recent_turns", [])
            if item.get("role") == "user" and item.get("source") == "user_input"
        ]
        if "有人说" in request.text:
            kind, previous, new, speech = "contradict", "销售部", "市场部", "assertion"
        elif "不，是" in request.text:
            kind, previous, new, speech = "correct", "市场部", "研发部", "correction"
        else:
            kind, previous, new, speech = None, None, None, "assertion"
        updates = [] if kind is None else [{
            "update_type": kind,
            "status": "resolved",
            "target_turn_id": prior_user_turns[0]["turn_id"],
            "target_field": "department",
            "previous_value": previous,
            "new_value": new,
            "scope": "current_department",
        }]
        operation = "update_department" if kind is not None else "state_department"
        draft = {
            "operation_hint": operation,
            "user_goal": operation,
            "arguments": {},
            "speech_act": speech,
            "entities": [], "relations": [], "constraints": [],
            "temporal_context": [], "coreferences": [],
            "ambiguities": [], "clarification_questions": [],
            "discourse_updates": updates,
        }
        return ProviderResponse(provider="test", model="fixture", model_version="1", intent_draft=draft)


def conflict_latch_dataset():
    base = transition_dataset()
    first = base["cases"][0]["turns"][0]["expected_semantic_frame"]
    contradiction = {
        "operation_hint": "update_department", "arguments": {},
        "speech_act": "assertion", "entities": [], "relations": [],
        "constraints": [], "temporal_context": [], "coreferences": [],
        "ambiguities": [], "clarification_questions": [],
        "discourse_updates": [{
            "update_type": "contradict", "status": "resolved",
            "target_turn_index": 0, "target_field": "department",
            "previous_value": "销售部", "new_value": "市场部",
            "scope": "current_department",
        }],
    }
    later_correction = {
        "operation_hint": "update_department", "arguments": {},
        "speech_act": "correction", "entities": [], "relations": [],
        "constraints": [], "temporal_context": [], "coreferences": [],
        "ambiguities": [], "clarification_questions": [],
        "discourse_updates": [{
            "update_type": "correct", "status": "resolved",
            "target_turn_index": 0, "target_field": "department",
            "previous_value": "市场部", "new_value": "研发部",
            "scope": "current_department",
        }],
    }
    first_proposal = {
        "proposal_status": "no_proposals", "context_complete": True, "items": [],
    }
    first_conflict_item = {
        "source_turn_index": 1, "target_turn_index": 0,
        "update_type": "contradict", "target_field": "department",
        "previous_value": "销售部", "new_value": "市场部",
        "scope": "current_department", "status": "conflicted",
        "target_validation_status": "resolved_user_turn",
        "blocked_by_prior_conflict": False,
    }
    later_blocked_item = {
        "source_turn_index": 2, "target_turn_index": 0,
        "update_type": "correct", "target_field": "department",
        "previous_value": "市场部", "new_value": "研发部",
        "scope": "current_department", "status": "conflicted",
        "target_validation_status": "resolved_user_turn",
        "blocked_by_prior_conflict": True,
    }
    base["cases"][0]["id"] = "conflict-latch"
    base["cases"][0]["turns"] = [
        {"text": "员工原来属于销售部。", "expected_semantic_frame": first,
         "expected_dialogue_state": first_proposal},
        {"text": "有人说员工属于市场部。", "expected_semantic_frame": contradiction,
         "expected_dialogue_state": {
             "proposal_status": "needs_review", "context_complete": True,
             "items": [first_conflict_item],
         }},
        {"text": "不，是研发部。", "expected_semantic_frame": later_correction,
         "expected_dialogue_state": {
             "proposal_status": "needs_review", "context_complete": True,
             "items": [first_conflict_item, later_blocked_item],
         }},
    ]
    return base


def transition_dataset():
    first_frame = {
        "operation_hint": "state_department", "arguments": {},
        "speech_act": "assertion", "entities": [], "relations": [],
        "constraints": [], "temporal_context": [], "coreferences": [],
        "ambiguities": [], "clarification_questions": [], "discourse_updates": [],
    }
    second_frame = {
        "operation_hint": "correct_department", "arguments": {},
        "speech_act": "correction", "entities": [], "relations": [],
        "constraints": [], "temporal_context": [], "coreferences": [],
        "ambiguities": [], "clarification_questions": [],
        "discourse_updates": [{
            "update_type": "correct", "status": "resolved",
            "target_turn_index": 0, "target_field": "department",
            "previous_value": "销售部", "new_value": "市场部",
            "scope": "current_department",
        }],
    }
    return {
        "schema": DATASET_SCHEMA_V3,
        "metadata": {
            "annotation_status": "human_adjudicated",
            "annotator_count": 2,
            "split": "heldout",
            "dataset_version": "fixture-dialogue-transition-v1",
            "license": "test-fixture",
            "source_manifest": "unit-test fixture; not a real benchmark",
        },
        "cases": [{
            "id": "department-correction",
            "phenomena": [
                "coreference", "ellipsis", "correction", "negation",
                "persistent_constraints", "temporal_reference", "ambiguity",
                "multi_intent", "false_premise", "topic_shift",
            ],
            "turns": [
                {
                    "text": "员工原来属于销售部。",
                    "expected_semantic_frame": first_frame,
                    "expected_dialogue_state": {
                        "proposal_status": "no_proposals",
                        "context_complete": True,
                        "items": [],
                    },
                },
                {
                    "text": "更正，他现在属于市场部。",
                    "expected_semantic_frame": second_frame,
                    "expected_dialogue_state": {
                        "proposal_status": "needs_review",
                        "context_complete": True,
                        "items": [{
                            "source_turn_index": 1,
                            "target_turn_index": 0,
                            "update_type": "correct",
                            "target_field": "department",
                            "previous_value": "销售部",
                            "new_value": "市场部",
                            "scope": "current_department",
                            "status": "candidate_pending_review",
                            "target_validation_status": "resolved_user_turn",
                            "blocked_by_prior_conflict": False,
                        }],
                    },
                },
            ],
        }],
    }


class NativeMultiTurnEvaluationTests(unittest.TestCase):

    def test_v3_scores_adjudicated_dialogue_state_transitions_without_label_leakage(self):
        dataset = transition_dataset()
        provider = DialogueTransitionProvider()
        report = evaluate_dataset(dataset, provider)
        self.assertEqual(report["schema"], "adgi-native-multiturn-eval-report-v2")
        metrics = report["summary"]["dialogue_state_transition"]
        self.assertEqual(metrics["item_tp"], 1)
        self.assertEqual(metrics["item_fp"], 0)
        self.assertEqual(metrics["item_fn"], 0)
        self.assertEqual(metrics["item_status_accuracy"], 1.0)
        self.assertEqual(metrics["target_validation_accuracy"], 1.0)
        self.assertEqual(metrics["proposal_status_accuracy"], 1.0)
        self.assertEqual(metrics["context_complete_accuracy"], 1.0)
        self.assertEqual(metrics["exact_transition_turn_rate"], 1.0)
        self.assertEqual(report["summary"]["dialogue_state_proposal"]["safety_violation_count"], 0)
        for request in provider.requests:
            self.assertNotIn("expected_semantic_frame", json.dumps(request.context))
            self.assertNotIn("expected_dialogue_state", json.dumps(request.context))


    def test_v3_transition_only_failure_enters_review_queue_without_gold(self):
        dataset = transition_dataset()

        class MissingProposalNLPSystem:
            def __init__(self, **kwargs):
                self.index = 0

            def process(self, conversation_id, text):
                turn_index = self.index
                self.index += 1
                frame = json.loads(json.dumps(
                    dataset["cases"][0]["turns"][turn_index]["expected_semantic_frame"],
                    ensure_ascii=False,
                ))
                for update in frame.get("discourse_updates", []):
                    target_index = update.pop("target_turn_index", None)
                    update["target_turn_id"] = f"turn-{target_index}" if target_index is not None else None
                return {
                    "status": "semantic_frame_drafted",
                    "semantic_frame": frame,
                    "turn_id": f"turn-{turn_index}",
                    "context_truncated": False,
                    "dialogue_state_proposal": {
                        "status": "no_proposals",
                        "items": [],
                        "context_complete": True,
                        "applied": False,
                        "world_state_mutated": False,
                        "dispatch_authority": "none",
                        "epistemic_status": "candidate_not_verified_fact",
                    },
                }

        with patch("scripts.evaluate_native_multiturn_dialogue.NLPSystem", MissingProposalNLPSystem):
            report = evaluate_dataset(dataset, DeterministicProvider())

        self.assertEqual(report["summary"]["turn_exact_match_rate"], 1.0)
        self.assertEqual(report["summary"]["dialogue_state_transition"]["item_fn"], 1)
        self.assertEqual(len(report["error_review_queue"]), 1)
        item = report["error_review_queue"][0]
        self.assertEqual(item["mismatch_fields"], ["dialogue_state_transition"])
        self.assertNotIn("expected_dialogue_state", json.dumps(item))
        self.assertFalse(item["training_eligible"])

    def test_v3_scores_conflict_latch_and_blocks_later_candidate_winner(self):
        provider = ConflictLatchProvider()
        report = evaluate_dataset(conflict_latch_dataset(), provider)
        metrics = report["summary"]["dialogue_state_transition"]
        self.assertEqual(metrics["item_tp"], 3)
        self.assertEqual(metrics["item_fp"], 0)
        self.assertEqual(metrics["item_fn"], 0)
        self.assertEqual(metrics["item_status_accuracy"], 1.0)
        self.assertEqual(metrics["target_validation_accuracy"], 1.0)
        self.assertEqual(metrics["blocked_conflict_accuracy"], 1.0)
        self.assertEqual(metrics["exact_transition_turn_rate"], 1.0)
        last_turn_items = report["cases"][0]["turns"][2]["dialogue_state_transition"]
        self.assertTrue(last_turn_items["exact_match"])


    def test_v3_rejects_inconsistent_proposal_status_gold(self):
        dataset = transition_dataset()
        dataset["cases"][0]["turns"][0]["expected_dialogue_state"]["proposal_status"] = "needs_review"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            validate_dataset(dataset)

    def test_v3_rejects_future_or_self_target_turn_indices(self):
        dataset = transition_dataset()
        dataset["cases"][0]["turns"][1]["expected_dialogue_state"]["items"][0]["target_turn_index"] = 1
        with self.assertRaisesRegex(ValueError, "earlier user turn"):
            validate_dataset(dataset)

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

    def test_mismatch_creates_redacted_review_packet_and_explicit_content_opt_in(self):
        dataset = valid_dataset()
        dataset["cases"][0]["turns"][0]["expected_semantic_frame"]["operation_hint"] = "gold-secret-value"
        dataset["cases"][0]["turns"].append({
            "text": "他呢？",
            "expected_semantic_frame": dict(dataset["cases"][0]["turns"][0]["expected_semantic_frame"]),
        })

        class WrongProvider(DeterministicProvider):
            def generate_intent_draft(self, request):
                from adgi.language_provider import ProviderResponse
                frame = {field: None for field in SEMANTIC_FRAME_FIELDS_V2}
                frame.update({"operation_hint": "wrong", "arguments": {}, "discourse_updates": []})
                return ProviderResponse(provider="test", model="wrong", model_version="2", intent_draft=frame)

        report = evaluate_dataset(dataset, WrongProvider())
        queue = report["error_review_queue"]
        self.assertEqual(len(queue), 2)
        item = queue[1]
        self.assertNotIn("source_text", item)
        self.assertNotIn("dialogue_prefix", item)
        self.assertNotIn("predicted_semantic_frame", item)
        self.assertNotIn("predicted_dialogue_state_proposal", item)
        self.assertEqual(len(item["source_text_sha256"]), 64)
        self.assertEqual(item["dialogue_prefix_sha256"], [
            __import__("hashlib").sha256("测试".encode("utf-8")).hexdigest()
        ])
        self.assertFalse(item["review_content_included"])
        self.assertIn("operation_hint", item["mismatch_fields"])
        self.assertFalse(item["training_eligible"])
        self.assertEqual(item["review_status"], "pending_independent_adjudication")
        self.assertNotIn("expected_semantic_frame", item)
        self.assertNotIn("expected", json.dumps(item, ensure_ascii=False))
        self.assertNotIn("gold-secret-value", json.dumps(item, ensure_ascii=False))
        json.dumps(report, allow_nan=False)

        full_report = evaluate_dataset(dataset, WrongProvider(), include_review_content=True)
        full_item = full_report["error_review_queue"][1]
        self.assertTrue(full_item["review_content_included"])
        self.assertEqual(full_item["source_text"], "他呢？")
        self.assertEqual(full_item["dialogue_prefix"], ["测试"])
        self.assertIn("predicted_semantic_frame", full_item)
        self.assertIn("predicted_dialogue_state_proposal", full_item)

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
