import hashlib
import json
import unittest

from adgi.expert_worker_runtime import ExpertInvocationResponse
from adgi.expert_orchestration import prepare_expert_orchestration
from adgi.expert_routing import propose_expert_routes
from adgi.expert_worker_runtime import EXPERT_DESCRIPTORS
from adgi.independent_review_runtime import (
    IndependentReviewError, build_expert_provider_map,
    prepare_independent_review_round, execute_independent_review_round,
    validate_review_rebuttals,
)


def candidate_for(text):
    item = {
        "schema": "adgi-task-model-candidate-v1", "candidate_id": "review-test",
        "provenance": {"conversation_id": "c", "turn_id": "t",
                       "interpretation_id": "i",
                       "source_text_digest": hashlib.sha256(text.encode()).hexdigest()},
        "source_text": text, "intent": {"operation_hint": "analyze", "user_goal": "review"},
        "entities": [], "candidate_arguments": {}, "constraints": [],
        "temporal_context": [], "coreferences": [], "unresolved_slots": [],
        "review_status": "awaiting_user_confirmation", "executable": False,
        "capability_id": None, "dispatch_authority": "none",
        "user_confirmed": False, "world_state_mutated": False,
    }
    raw = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    item["candidate_digest"] = hashlib.sha256(raw.encode()).hexdigest()
    return item


class FakeProvider:
    def __init__(self, provider_id, model, findings=None):
        self.provider_id, self.model = provider_id, model
        self.findings = findings or []

    def invoke_expert(self, request):
        return ExpertInvocationResponse(
            status="succeeded", provider_id=self.provider_id, model_id=self.model,
            output={"findings": self.findings},
        )


class IndependentReviewTests(unittest.TestCase):
    def setUp(self):
        text = "请优化门店排班计划并进行数据分析和报表"
        candidate = candidate_for(text)
        route = propose_expert_routes(candidate)
        self.plan = prepare_expert_orchestration(candidate, route, [{
            "work_item_id": "analysis", "expert_id": "data_analysis_expert",
            "expert_version": "1.0.0", "objective": "分析数据",
            "depends_on": [], "required_evidence": ["dataset"],
            "expected_outputs": ["summary"],
        }])
        self.author = FakeProvider("provider-a", "model-a")
        self.reviewer = FakeProvider("provider-b", "model-b", [{
            "claim_id": "c1", "finding_type": "unsupported",
            "rationale": "引用不足以支持结论", "evidence_refs": ["dataset:1"],
        }])
        self.providers = {"data_analysis_expert": self.author,
                          "research_expert": self.reviewer}
        self.worker = {
            "schema": "adgi-expert-worker-result-v1", "run_id": "r", "task_id": "t",
            "work_item_id": "analysis", "attempt_id": "a",
            "expert_id": "data_analysis_expert", "expert_version": "1.0.0",
            "plan_digest": self.plan["plan_digest"],
            "task_candidate_digest": self.plan["task_candidate_digest"],
            "provider_id": "provider-a", "model_id": "model-a", "status": "succeeded",
            "output": {"summary": "candidate", "claims": [{
                "claim_id": "c1", "value": "某项经营结论",
                "evidence_refs": ["dataset:1"],
            }]},
            "executable": False, "dispatch_authority": "none",
            "world_state_mutated": False,
        }

    def test_builds_per_expert_map_without_implicit_fallback(self):
        mapped = build_expert_provider_map(self.providers)
        self.assertEqual(set(mapped), {"data_analysis_expert", "research_expert"})
        self.assertNotIn("planning_optimization_expert", mapped)

    def test_rejects_unknown_expert_and_bad_provider(self):
        with self.assertRaises(IndependentReviewError):
            build_expert_provider_map({"unknown": self.author})
        with self.assertRaises(IndependentReviewError):
            build_expert_provider_map({"research_expert": object()})

    def test_same_model_identity_is_not_independent(self):
        same = FakeProvider("provider-a", "model-a")
        round_ = prepare_independent_review_round(
            self.plan, [self.worker],
            {"data_analysis_expert": self.author, "research_expert": same})
        self.assertEqual(round_["status"], "independence_unavailable")
        self.assertEqual(round_["unavailable"][0]["status"], "independence_unavailable")
        self.assertEqual(round_["assignments"], [])

    def test_missing_reviewer_is_not_fabricated(self):
        round_ = prepare_independent_review_round(
            self.plan, [self.worker], {"data_analysis_expert": self.author})
        self.assertEqual(round_["status"], "independence_unavailable")

    def test_rejects_worker_result_from_other_plan(self):
        worker = dict(self.worker, plan_digest="0" * 64)
        with self.assertRaises(IndependentReviewError):
            prepare_independent_review_round(self.plan, [worker], self.providers)

    def test_review_round_digest_and_claim_binding(self):
        round_ = prepare_independent_review_round(self.plan, [self.worker], self.providers)
        self.assertEqual(round_["status"], "ready")
        self.assertEqual(round_["assignments"][0]["reviewer_expert_id"], "research_expert")
        tampered = dict(round_)
        tampered["assignments"] = []
        with self.assertRaises(IndependentReviewError):
            execute_independent_review_round(
                self.plan, tampered, self.providers, run_id="r", task_id="t")

    def test_rejects_worker_identity_that_differs_from_configured_author(self):
        forged = dict(self.worker, provider_id="provider-b", model_id="model-b")
        with self.assertRaises(IndependentReviewError):
            prepare_independent_review_round(self.plan, [forged], self.providers)

    def test_rejects_claim_tampering_inside_recomputed_review_round(self):
        round_ = prepare_independent_review_round(self.plan, [self.worker], self.providers)
        tampered = json.loads(json.dumps(round_))
        tampered["assignments"][0]["claim"]["value"] = "被替换的结论"
        body = dict(tampered)
        body.pop("round_digest", None)
        tampered["round_digest"] = hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        with self.assertRaises(IndependentReviewError):
            execute_independent_review_round(
                self.plan, tampered, self.providers, run_id="r", task_id="t")

    def test_rejects_review_record_tampering_before_rebuttal(self):
        round_ = prepare_independent_review_round(self.plan, [self.worker], self.providers)
        result = execute_independent_review_round(
            self.plan, round_, self.providers, run_id="r", task_id="t")
        tampered = json.loads(json.dumps(result))
        tampered["records"][0]["findings"][0]["rationale"] = "被篡改的审查意见"
        body = dict(tampered)
        body.pop("result_digest", None)
        tampered["result_digest"] = hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        with self.assertRaises(IndependentReviewError):
            validate_review_rebuttals(tampered, [])

    def test_executes_distinct_reviewer_and_preserves_original_claim(self):
        round_ = prepare_independent_review_round(self.plan, [self.worker], self.providers)
        result = execute_independent_review_round(
            self.plan, round_, self.providers, run_id="r", task_id="t")
        self.assertEqual(result["status"], "reviewed")
        record = result["records"][0]
        self.assertEqual(record["claim_id"], "c1")
        self.assertNotEqual(record["author_identity"], record["reviewer_identity"])
        self.assertEqual(record["findings"][0]["finding_type"], "unsupported")
        self.assertFalse(result["executable"])

    def test_rejects_fabricated_evidence_and_wrong_claim(self):
        bad = FakeProvider("provider-b", "model-b", [{
            "claim_id": "other", "finding_type": "unsupported",
            "rationale": "no", "evidence_refs": ["invented"],
        }])
        providers = {"data_analysis_expert": self.author, "research_expert": bad}
        round_ = prepare_independent_review_round(self.plan, [self.worker], providers)
        with self.assertRaises(IndependentReviewError):
            execute_independent_review_round(
                self.plan, round_, providers, run_id="r", task_id="t")

    def test_rebuttal_requires_original_author_identity_and_keeps_human_gate(self):
        round_ = prepare_independent_review_round(self.plan, [self.worker], self.providers)
        result = execute_independent_review_round(
            self.plan, round_, self.providers, run_id="r", task_id="t")
        record = result["records"][0]
        with self.assertRaises(IndependentReviewError):
            validate_review_rebuttals(result, [{
                "review_record_digest": record["record_digest"],
                "provider_id": "wrong", "model_id": "wrong", "response": "反驳",
            }])
        rebuttal_set = validate_review_rebuttals(result, [{
            "review_record_digest": record["record_digest"],
            "provider_id": "provider-a", "model_id": "model-a", "response": "原作者回应",
        }])
        self.assertFalse(rebuttal_set["automatic_adjudication"])
        self.assertEqual(rebuttal_set["status"], "ready_for_human_adjudication")

    def test_duplicate_claim_review_not_implicitly_resolved(self):
        duplicate = dict(self.worker)
        duplicate["work_item_id"] = "analysis"
        with self.assertRaises(IndependentReviewError):
            prepare_independent_review_round(self.plan, [self.worker, duplicate], self.providers)


if __name__ == "__main__":
    unittest.main()
