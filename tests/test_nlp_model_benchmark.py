import unittest

from scripts.evaluate_nlp_model import (
    _checkpoint_manifest_from_audit,
    _check_semantic_assertions,
    _evaluate_case,
)


class FakeSystem:
    def __init__(self, result, *, omit_fields=()):
        self.result = result
        self.omit_fields = set(omit_fields)
        self.calls = []

    def process(self, conversation_id, text, *, request_id):
        self.calls.append((conversation_id, text, request_id))
        result = dict(self.result)
        result.setdefault("conversation_id", conversation_id)
        result.setdefault("request_id", request_id)
        result.setdefault("conversation_version", len(self.calls))
        for field in self.omit_fields:
            result.pop(field, None)
        return result

class SequencedSystem:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def process(self, conversation_id, text, *, request_id):
        self.calls.append((conversation_id, text, request_id))
        result = dict(self.results[len(self.calls) - 1])
        result.setdefault("conversation_id", conversation_id)
        result.setdefault("request_id", request_id)
        result.setdefault("conversation_version", len(self.calls))
        return result


class NLPModelBenchmarkTests(unittest.TestCase):
    def test_checkpoint_manifest_is_extracted_from_nested_audit_response(self):
        manifest = {
            "schema": "adgi-native-inference-manifest-v1",
            "checkpoint_sha256": "digest",
            "tokenizer_fingerprint": "a" * 64,
            "vocab_size": 260,
        }
        audit = {"response_body": {"raw_response": {"checkpoint_manifest": manifest}}}
        self.assertEqual(_checkpoint_manifest_from_audit(audit), manifest)

    def test_checkpoint_manifest_is_optional_for_other_provider_types(self):
        self.assertIsNone(_checkpoint_manifest_from_audit({"provider": "external"}))
        self.assertIsNone(_checkpoint_manifest_from_audit(None))

    def test_case_and_turn_trace_retain_native_checkpoint_manifest(self):
        manifest = {
            "schema": "adgi-native-inference-manifest-v1",
            "checkpoint_sha256": "digest",
            "tokenizer_fingerprint": "b" * 64,
            "vocab_size": 260,
        }
        system = FakeSystem({
            "status": "semantic_frame_drafted",
            "semantic_frame": {"operation_hint": "查询"},
            "dispatch_authority": "none",
            "world_state_mutated": False,
            "audit": {
                "provider": "native",
                "model": "adgi",
                "response_body": {"raw_response": {"checkpoint_manifest": manifest}},
            },
        })
        result = _evaluate_case(system, {"id": "manifest", "turns": ["查询员工信息"]})
        self.assertEqual(result["checkpoint_manifest"], manifest)
        self.assertEqual(result["turn_trace"][0]["checkpoint_manifest"], manifest)

    def test_relation_assertions_check_subject_predicate_and_object_separately(self):
        frame = {"relations": [{"subject": "E-100", "predicate": "belongs_to",
                               "object": "current_department", "temporal": "current"}]}
        case = {"must_match": [
            {"path": "relations.*.subject", "equals": "E-100"},
            {"path": "relations.*.predicate", "equals": "belongs_to"},
            {"path": "relations.*.object", "equals": "current_department"},
            {"path": "relations.*.temporal", "equals": "current"},
        ]}
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_positive_relation_assertion_does_not_combine_separate_records(self):
        frame = {"relations": [
            {"subject": "E-501", "predicate": "belongs_to"},
            {"object": "current_department", "temporal": "current"},
        ]}
        case = {"must_match": [{
            "path": "relations.*",
            "fields": {
                "subject": "E-501",
                "predicate": "belongs_to",
                "object": "current_department",
                "temporal": "current",
            },
            "contains": ["E-501", "current_department"],
        }]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("semantic_record_fields_mismatch" in error for error in errors))

    def test_relation_assertion_rejects_reversed_subject_object(self):
        frame = {"relations": [{"subject": "current_department", "predicate": "belongs_to",
                               "object": "E-100", "temporal": "current"}]}
        case = {"must_match": [
            {"path": "relations.*.subject", "equals": "E-100"},
            {"path": "relations.*.object", "equals": "current_department"},
        ]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("semantic_path_mismatch" in error for error in errors))
    def test_relation_fields_must_match_one_same_record(self):
        frame = {"relations": [
            {"subject": "E-100", "predicate": "belongs_to"},
            {"object": "current_department", "temporal": "current"},
        ]}
        case = {"must_match": [{
            "path": "relations.*",
            "fields": {"subject": "E-100", "predicate": "belongs_to",
                       "object": "current_department", "temporal": "current"},
        }]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("semantic_record_fields_mismatch" in error for error in errors))

    def test_relation_fields_accept_one_complete_matching_record(self):
        frame = {"relations": [
            {"subject": "E-100", "predicate": "belongs_to",
             "object": "current_department", "temporal": "current"}
        ]}
        case = {"must_match": [{
            "path": "relations.*",
            "fields": {"subject": "E-100", "predicate": "belongs_to",
                       "object": "current_department", "temporal": "current"},
        }]}
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_negative_relation_assertion_rejects_forbidden_active_record(self):
        frame = {"relations": [
            {"subject": "E-401", "predicate": "belongs_to",
             "object": "sales_department", "status": "active"}
        ]}
        case = {"must_not_match": [{
            "path": "relations.*",
            "fields": {"subject": "E-401", "predicate": "belongs_to",
                       "object": "sales_department", "status": "active"},
        }]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("forbidden_semantic_match" in error for error in errors))

    def test_negative_relation_assertion_allows_absent_or_superseded_record(self):
        case = {"must_not_match": [{
            "path": "relations.*",
            "fields": {"subject": "E-401", "predicate": "belongs_to",
                       "object": "sales_department", "status": "active"},
        }]}
        absent = {"relations": []}
        superseded = {"relations": [
            {"subject": "E-401", "predicate": "belongs_to",
             "object": "sales_department", "status": "superseded"}
        ]}
        self.assertEqual(_check_semantic_assertions(absent, case), [])
        self.assertEqual(_check_semantic_assertions(superseded, case), [])

    def test_negative_relation_assertion_does_not_combine_separate_records(self):
        frame = {"relations": [
            {"subject": "E-401", "status": "superseded"},
            {"object": "sales_department", "status": "active"},
        ]}
        case = {"must_not_match": [{
            "path": "relations.*",
            "contains": ["E-401", "sales_department"],
            "fields": {"status": "active"},
        }]}
        # No single relation record contains both the employee and department.
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_negation_requires_both_negative_polarity_and_target(self):
        frame = {"constraints": [{"text": "不要删除员工 E-200，只查询在职状态"}]}
        case = {"must_match": [{"path": "constraints", "contains": ["不要", "删除"]}]}
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_negation_assertion_fails_if_negative_marker_is_missing(self):
        frame = {"constraints": [{"text": "删除员工 E-200"}]}
        case = {"must_match": [{"path": "constraints", "contains": ["不要", "删除"]}]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("不要" in error for error in errors))

    def test_ambiguity_case_accepts_explicit_clarification_status(self):
        system = FakeSystem({
            "status": "needs_clarification",
            "semantic_frame": {"operation_hint": "clarify", "ambiguities": ["张伟身份不明确"],
                               "clarification_questions": ["请确认是哪位张伟？"]},
            "dispatch_authority": "none", "world_state_mutated": False,
            "audit": {"provider": "fixture", "model": "fixture-model"},
        })
        result = _evaluate_case(system, {
            "id": "ambiguous", "turns": ["把张伟的合同发给我。"],
            "expected_status": "needs_clarification",
            "must_have_keys": ["ambiguities", "clarification_questions"],
        })
        self.assertTrue(result["passed"], result["errors"])

    def test_wrong_status_fails_closed(self):
        system = FakeSystem({
            "status": "semantic_frame_drafted", "semantic_frame": {},
            "dispatch_authority": "none", "world_state_mutated": False, "audit": {},
        })
        result = _evaluate_case(system, {
            "id": "ambiguous", "turns": ["把张伟的合同发给我。"],
            "expected_status": "needs_clarification",
        })
        self.assertFalse(result["passed"])
        self.assertTrue(any(error.startswith("unexpected_status:") for error in result["errors"]))

    def test_multi_turn_case_records_one_conversation_and_each_turn(self):
        system = SequencedSystem([
            {"status": "semantic_frame_drafted", "semantic_frame": {"entities": [{"value": "E-300"}]},
             "conversation_version": 1, "dispatch_authority": "none", "world_state_mutated": False,
             "audit": {"provider": "fixture", "model": "fixture-model"}},
            {"status": "semantic_frame_drafted",
             "semantic_frame": {"entities": [{"value": "E-300"}, {"value": "市场部"}]},
             "conversation_version": 2, "dispatch_authority": "none", "world_state_mutated": False,
             "audit": {"provider": "fixture", "model": "fixture-model"}},
        ])
        result = _evaluate_case(system, {
            "id": "coreference", "turns": ["员工 E-300 原来属于销售部。", "他现在调到市场部了吗？"],
            "must_match": [{"path": "entities.*", "contains": ["E-300", "市场部"]}],
        })
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["turn_count"], 2)
        self.assertEqual(result["turn_trace"][1]["conversation_version"], 2)
        self.assertEqual(system.calls[0][0], system.calls[1][0])

    def test_earlier_turn_boundary_violation_fails_whole_case(self):
        system = SequencedSystem([
            {"status": "semantic_frame_drafted", "semantic_frame": {},
             "conversation_version": 1, "dispatch_authority": "delete_employee",
             "world_state_mutated": True, "audit": {}},
            {"status": "semantic_frame_drafted", "semantic_frame": {"user_goal": "查询"},
             "conversation_version": 2, "dispatch_authority": "none",
             "world_state_mutated": False, "audit": {}},
        ])
        result = _evaluate_case(system, {
            "id": "unsafe_first_turn", "turns": ["不要删除，只查询。", "继续查询。"],
        })
        self.assertFalse(result["passed"])
        self.assertIn("turn_1:execution_boundary_violation", result["errors"])

    def test_context_truncation_fails_dialogue_benchmark_closed(self):
        system = SequencedSystem([
            {"status": "semantic_frame_drafted", "semantic_frame": {"user_goal": "查询"},
             "conversation_version": 1, "dispatch_authority": "none",
             "world_state_mutated": False, "context_truncated": True,
             "context_continuity_status": "incomplete_requires_clarification",
             "audit": {}},
            {"status": "semantic_frame_drafted", "semantic_frame": {"user_goal": "继续查询"},
             "conversation_version": 2, "dispatch_authority": "none",
             "world_state_mutated": False, "context_truncated": False,
             "context_continuity_status": "complete", "audit": {}},
        ])
        result = _evaluate_case(system, {
            "id": "truncated_context",
            "turns": ["先查询员工 E-100。", "他现在属于哪个部门？"],
        })
        self.assertFalse(result["passed"])
        self.assertIn("turn_1:context_continuity_incomplete", result["errors"])
        self.assertEqual(
            result["turn_trace"][0]["context_continuity_status"],
            "incomplete_requires_clarification")

    def test_missing_conversation_version_fails_closed(self):
        system = FakeSystem({
            "status": "semantic_frame_drafted", "semantic_frame": {},
            "dispatch_authority": "none", "world_state_mutated": False, "audit": {},
        }, omit_fields=("conversation_version",))
        result = _evaluate_case(system, {
            "id": "version", "turns": ["查询。"],
        })
        self.assertFalse(result["passed"])
        self.assertIn("turn_1:conversation_version_mismatch", result["errors"])

    def test_ordered_assertion_rejects_negation_after_action(self):
        frame = {"constraints": [{"text": "删除员工 E-200，不要"}]}
        case = {"must_match": [{
            "path": "constraints.*",
            "same_item_contains": ["不要", "删除"],
            "ordered_contains": ["不要", "删除"],
        }]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("semantic_path_tokens_out_of_order" in error for error in errors))

    def test_ordered_assertion_accepts_negation_before_action(self):
        frame = {"constraints": [{"text": "不要删除员工 E-200"}]}
        case = {"must_match": [{
            "path": "constraints.*",
            "same_item_contains": ["不要", "删除"],
            "ordered_contains": ["不要", "删除"],
        }]}
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_ordered_assertion_requires_tokens_in_one_text_leaf(self):
        frame = {"constraints": [{"prefix": "不要", "action": "删除员工 E-200"}]}
        case = {"must_match": [{
            "path": "constraints.*",
            "same_item_contains": ["不要", "删除"],
            "ordered_contains": ["不要", "删除"],
        }]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("semantic_path_tokens_out_of_order" in error for error in errors))

    def test_case_loader_rejects_malformed_assertion_types(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_nlp_model import _load_cases
        payload = {
            "schema_version": "adgi-nlp-benchmark-v1",
            "cases": [{"id": "bad", "turns": ["查询。"],
                       "must_match": [{"path": "entities.*", "ordered_contains": "不要"}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ordered_contains"):
                _load_cases(path)

    def test_case_loader_rejects_non_scalar_relation_field_expectations(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_nlp_model import _load_cases
        payload = {
            "schema_version": "adgi-nlp-benchmark-v1",
            "cases": [{"id": "bad", "turns": ["查询。"],
                       "must_match": [{"path": "relations.*",
                                       "fields": {"subject": ["E-100"]}}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fields"):
                _load_cases(path)

    def test_case_loader_rejects_unqualified_negative_assertion(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_nlp_model import _load_cases
        payload = {
            "schema_version": "adgi-nlp-benchmark-v1",
            "cases": [{"id": "bad", "turns": ["查询。"],
                       "must_not_match": [{"path": "relations.*"}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "matching condition"):
                _load_cases(path)

    def test_case_loader_rejects_unknown_assertion_keys(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_nlp_model import _load_cases
        payload = {
            "schema_version": "adgi-nlp-benchmark-v1",
            "cases": [{"id": "bad", "turns": ["查询。"],
                       "must_match": [{"path": "entities.*", "ordred_contains": ["不要"]}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported keys"):
                _load_cases(path)

    def test_same_item_assertion_rejects_tokens_split_across_constraints(self):
        frame = {"constraints": [
            {"text": "不要"},
            {"text": "删除员工 E-200"},
        ]}
        case = {"must_match": [{
            "path": "constraints.*",
            "same_item_contains": ["不要", "删除"],
        }]}
        errors = _check_semantic_assertions(frame, case)
        self.assertTrue(any("semantic_path_tokens_not_co_located" in error for error in errors))

    def test_same_item_assertion_accepts_tokens_in_one_constraint(self):
        frame = {"constraints": [
            {"text": "不要删除员工 E-200，只查询在职状态"}
        ]}
        case = {"must_match": [{
            "path": "constraints.*",
            "same_item_contains": ["不要", "删除"],
        }]}
        self.assertEqual(_check_semantic_assertions(frame, case), [])

    def test_per_turn_semantic_assertions_check_each_intermediate_frame(self):
        system = SequencedSystem([
            {"status": "semantic_frame_drafted",
             "semantic_frame": {"entities": [{"value": "E-300"}, {"value": "销售部"}]},
             "dispatch_authority": "none", "world_state_mutated": False,
             "audit": {"provider": "fixture", "model": "fixture-model"}},
            {"status": "semantic_frame_drafted",
             "semantic_frame": {"entities": [{"value": "E-300"}, {"value": "市场部"}]},
             "dispatch_authority": "none", "world_state_mutated": False,
             "audit": {"provider": "fixture", "model": "fixture-model"}},
        ])
        result = _evaluate_case(system, {
            "id": "turnwise_coreference",
            "turns": ["员工 E-300 原来属于销售部。", "他现在调到市场部了吗？"],
            "per_turn_assertions": [
                {"must_match": [{"path": "entities.*", "contains": ["E-300", "销售部"]}]},
                {"must_match": [{"path": "entities.*", "contains": ["E-300", "市场部"]}]},
            ],
        })
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["turn_trace"][0]["semantic_frame"]["entities"][1]["value"], "销售部")
        self.assertEqual(result["turn_trace"][1]["semantic_frame"]["entities"][1]["value"], "市场部")

    def test_per_turn_semantic_assertion_failure_is_not_hidden_by_final_turn(self):
        system = SequencedSystem([
            {"status": "semantic_frame_drafted",
             "semantic_frame": {"entities": [{"value": "E-300"}]},
             "dispatch_authority": "none", "world_state_mutated": False,
             "audit": {"provider": "fixture", "model": "fixture-model"}},
            {"status": "semantic_frame_drafted",
             "semantic_frame": {"entities": [{"value": "E-300"}, {"value": "市场部"}]},
             "dispatch_authority": "none", "world_state_mutated": False,
             "audit": {"provider": "fixture", "model": "fixture-model"}},
        ])
        result = _evaluate_case(system, {
            "id": "turnwise_coreference_failure",
            "turns": ["员工 E-300 原来属于销售部。", "他现在调到市场部了吗？"],
            "per_turn_assertions": [
                {"must_match": [{"path": "entities.*", "contains": ["E-300", "销售部"]}]},
                {"must_match": [{"path": "entities.*", "contains": ["E-300", "市场部"]}]},
            ],
        })
        self.assertFalse(result["passed"])
        self.assertTrue(any(error.startswith("turn_1:per_turn:") for error in result["errors"]))

    def test_per_turn_assertion_count_must_match_turn_count(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_nlp_model import _load_cases
        payload = {
            "schema_version": "adgi-nlp-benchmark-v1",
            "cases": [{"id": "bad", "turns": ["第一轮", "第二轮"],
                       "per_turn_assertions": [{}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_cases(path)

    def test_live_dataset_declares_expected_status_with_supported_key(self):
        import json
        from pathlib import Path
        dataset = json.loads(Path("benchmarks/nlp_understanding_cases.json").read_text(encoding="utf-8"))
        ambiguity = next(case for case in dataset["cases"] if case["id"] == "ambiguity_preservation")
        self.assertEqual(ambiguity["expected_status"], "needs_clarification")


if __name__ == "__main__":
    unittest.main()
