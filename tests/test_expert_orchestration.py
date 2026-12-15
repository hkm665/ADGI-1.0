import hashlib
import json
import unittest

from adgi.expert_routing import propose_expert_routes
from adgi.expert_orchestration import (
    ExpertOrchestrationError,
    prepare_expert_orchestration,
    reconcile_expert_results,
)
from adgi.capability_registry import describe_capabilities, handlers


def candidate_for(text):
    item = {
        "schema": "adgi-task-model-candidate-v1",
        "candidate_id": "orchestration-test",
        "provenance": {
            "conversation_id": "c1",
            "turn_id": "t1",
            "interpretation_id": "i1",
            "source_text_digest": hashlib.sha256(text.encode()).hexdigest(),
        },
        "source_text": text,
        "intent": {"operation_hint": "untrusted", "user_goal": "optimize"},
        "entities": [],
        "candidate_arguments": {},
        "constraints": [],
        "temporal_context": [],
        "coreferences": [],
        "unresolved_slots": [],
        "review_status": "awaiting_user_confirmation",
        "executable": False,
        "capability_id": None,
        "dispatch_authority": "none",
        "user_confirmed": False,
        "world_state_mutated": False,
    }
    raw = json.dumps(item, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)
    item["candidate_digest"] = hashlib.sha256(raw.encode()).hexdigest()
    return item


class ExpertOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.candidate = candidate_for("请优化门店排班计划并进行数据分析和报表")
        self.route = propose_expert_routes(self.candidate)
        self.items = [
            {
                "work_item_id": "plan",
                "expert_id": "planning_optimization_expert",
                "expert_version": "1.0.0",
                "objective": "建立门店排班优化方案和约束清单",
                "depends_on": [],
                "required_evidence": ["demand_forecast", "labor_constraints"],
                "expected_outputs": ["schedule_options", "assumption_register"],
            },
            {
                "work_item_id": "analysis",
                "expert_id": "data_analysis_expert",
                "expert_version": "1.0.0",
                "objective": "分析排班所需的历史业务数据",
                "depends_on": [],
                "required_evidence": ["source_dataset"],
                "expected_outputs": ["data_quality_report"],
            },
            {
                "work_item_id": "review",
                "expert_id": "data_analysis_expert",
                "expert_version": "1.0.0",
                "objective": "基于前两项输出进行交叉核验",
                "depends_on": ["plan", "analysis"],
                "required_evidence": ["schedule_options", "data_quality_report"],
                "expected_outputs": ["cross_check"],
            },
        ]

    def make_plan(self):
        return prepare_expert_orchestration(self.candidate, self.route, self.items)

    def test_builds_bounded_dag_and_parallel_waves(self):
        plan = self.make_plan()
        self.assertEqual(plan["execution_waves"], [["analysis", "plan"], ["review"]])
        self.assertEqual(plan["max_parallel_items"], 2)
        self.assertFalse(plan["executable"])
        self.assertEqual(plan["dispatch_authority"], "none")
        self.assertEqual(plan["execution_mode"], "proposal_only_no_expert_invocation")

    def test_rejects_routing_proposal_from_another_candidate(self):
        other = candidate_for("请优化门店排班计划并进行数据分析和报表")
        other["candidate_id"] = "changed"
        raw = {key: value for key, value in other.items() if key != "candidate_digest"}
        encoded = json.dumps(raw, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        other["candidate_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
        with self.assertRaisesRegex(ExpertOrchestrationError, "does not belong"):
            prepare_expert_orchestration(other, self.route, self.items)

    def test_rejects_forged_expert_added_to_routing_proposal(self):
        forged = json.loads(json.dumps(self.route))
        forged["proposals"].append({
            "expert_id": "research_expert",
            "expert_version": "1.0.0",
        })
        items = [dict(self.items[0], expert_id="research_expert")]
        with self.assertRaisesRegex(ExpertOrchestrationError, "recomputed route"):
            prepare_expert_orchestration(self.candidate, forged, items)

    def test_rejects_unresolved_task_candidate(self):
        unresolved = json.loads(json.dumps(self.candidate))
        unresolved["review_status"] = "needs_clarification"
        unsigned = {key: value for key, value in unresolved.items()
                    if key != "candidate_digest"}
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        unresolved["candidate_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
        with self.assertRaisesRegex(ExpertOrchestrationError, "unresolved"):
            prepare_expert_orchestration(
                unresolved, propose_expert_routes(unresolved), self.items)

    def test_rejects_unproposed_expert_or_version(self):
        items = [dict(self.items[0], expert_id="research_expert")]
        with self.assertRaisesRegex(ExpertOrchestrationError, "not present"):
            prepare_expert_orchestration(self.candidate, self.route, items)

    def test_rejects_dependency_cycle(self):
        items = [
            dict(self.items[0], depends_on=["analysis"]),
            dict(self.items[1], depends_on=["plan"]),
        ]
        with self.assertRaisesRegex(ExpertOrchestrationError, "cycle"):
            prepare_expert_orchestration(self.candidate, self.route, items)

    def test_rejects_duplicate_and_unknown_dependencies(self):
        items = [dict(self.items[0], depends_on=["missing"])]
        with self.assertRaisesRegex(ExpertOrchestrationError, "unknown dependencies"):
            prepare_expert_orchestration(self.candidate, self.route, items)

    def test_reconciliation_preserves_conflicts_and_rejects_unsupported_claims(self):
        plan = self.make_plan()
        results = [
            {
                "work_item_id": "plan",
                "expert_id": "planning_optimization_expert",
                "expert_version": "1.0.0",
                "task_candidate_digest": self.candidate["candidate_digest"],
                "claims": [
                    {"claim_id": "weekly_hours", "value": 40, "evidence_refs": ["dataset:A"]},
                    {"claim_id": "store_count", "value": 12, "evidence_refs": []},
                ],
            },
            {
                "work_item_id": "analysis",
                "expert_id": "data_analysis_expert",
                "expert_version": "1.0.0",
                "task_candidate_digest": self.candidate["candidate_digest"],
                "claims": [
                    {"claim_id": "weekly_hours", "value": 36, "evidence_refs": ["dataset:B"]},
                ],
            },
            {
                "work_item_id": "review",
                "expert_id": "data_analysis_expert",
                "expert_version": "1.0.0",
                "task_candidate_digest": self.candidate["candidate_digest"],
                "claims": [
                    {"claim_id": "cross_check", "value": "reviewed", "evidence_refs": ["review:1"]},
                ],
            },
        ]
        report = reconcile_expert_results(plan, results)
        self.assertEqual(report["status"], "conflicts_detected")
        self.assertEqual(report["conflicts"][0]["claim_id"], "weekly_hours")
        self.assertEqual(report["conflicts"][0]["resolution"],
                         "unresolved_human_or_independent_review_required")
        self.assertEqual(report["unsupported_claims"][0]["claim_id"], "store_count")
        self.assertFalse(report["automatic_conflict_resolution"])
        self.assertFalse(report["executable"])

    def test_reconciliation_rejects_wrong_provenance_and_reports_missing_work(self):
        plan = self.make_plan()
        result = {
            "work_item_id": "plan",
            "expert_id": "planning_optimization_expert",
            "expert_version": "1.0.0",
            "task_candidate_digest": "wrong",
            "claims": [],
        }
        report = reconcile_expert_results(plan, [result])
        self.assertEqual(report["status"], "incomplete")
        self.assertIn("plan", report["missing_work_items"])
        self.assertIn("analysis", report["missing_work_items"])
        self.assertTrue(report["invalid_results"])

    def test_plan_digest_tampering_is_rejected(self):
        plan = self.make_plan()
        plan["execution_waves"] = [["review"]]
        with self.assertRaisesRegex(ExpertOrchestrationError, "digest mismatch"):
            reconcile_expert_results(plan, [])

    def test_runtime_exposes_both_orchestration_stages(self):
        names = {item["task_type"] for item in describe_capabilities()}
        self.assertIn("nlp_expert_orchestration_plan", names)
        self.assertIn("nlp_expert_result_reconciliation", names)
        plan = handlers()["nlp_expert_orchestration_plan"]({
            "task_candidate": self.candidate,
            "routing_proposal": self.route,
            "work_items": self.items,
        })
        report = handlers()["nlp_expert_result_reconciliation"]({
            "orchestration_plan": plan,
            "results": [],
        })
        self.assertEqual(report["status"], "incomplete")
        self.assertFalse(report["executable"])


    def test_reconciliation_rejects_malformed_provenance_digest_and_duplicate_claim_ids(self):
        plan = self.make_plan()
        plan["task_candidate_digest"] = "not-a-sha256"
        unsigned = {key: value for key, value in plan.items() if key != "plan_digest"}
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        plan["plan_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
        with self.assertRaisesRegex(ExpertOrchestrationError, "SHA-256"):
            reconcile_expert_results(plan, [])

        plan = self.make_plan()
        result = {
            "work_item_id": "plan",
            "expert_id": "planning_optimization_expert",
            "expert_version": "1.0.0",
            "task_candidate_digest": self.candidate["candidate_digest"],
            "claims": [
                {"claim_id": "same", "value": "A", "evidence_refs": ["dataset:A"]},
                {"claim_id": "same", "value": "A", "evidence_refs": ["dataset:A"]},
            ],
        }
        report = reconcile_expert_results(plan, [result])
        self.assertEqual(report["status"], "incomplete")
        self.assertTrue(any("duplicate claim_id" in item["reason"]
                            for item in report["invalid_results"]))

    def test_reconciliation_revalidates_plan_structure_even_with_recomputed_digest(self):
        plan = self.make_plan()
        plan["execution_waves"] = [["review"]]
        unsigned = {key: value for key, value in plan.items() if key != "plan_digest"}
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        plan["plan_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
        with self.assertRaisesRegex(ExpertOrchestrationError, "execution waves"):
            reconcile_expert_results(plan, [])

    def test_reconciliation_bounds_claim_count_and_evidence_references(self):
        plan = self.make_plan()
        excessive_claims = {
            "work_item_id": "plan",
            "expert_id": "planning_optimization_expert",
            "expert_version": "1.0.0",
            "task_candidate_digest": self.candidate["candidate_digest"],
            "claims": [{"claim_id": f"claim-{i}", "value": i, "evidence_refs": []}
                       for i in range(65)],
        }
        report = reconcile_expert_results(plan, [excessive_claims])
        self.assertEqual(report["status"], "incomplete")
        self.assertTrue(any("per-result limit" in item["reason"]
                            for item in report["invalid_results"]))

        excessive_evidence = dict(excessive_claims)
        excessive_evidence["claims"] = [{
            "claim_id": "too-many-evidence",
            "value": "candidate",
            "evidence_refs": [f"ref-{i}" for i in range(33)],
        }]
        report = reconcile_expert_results(plan, [excessive_evidence])
        self.assertEqual(report["status"], "incomplete")
        self.assertTrue(any("evidence_refs" in item["reason"]
                            for item in report["invalid_results"]))

    def test_reconciliation_rejects_oversized_claim_value(self):
        plan = self.make_plan()
        result = {
            "work_item_id": "plan",
            "expert_id": "planning_optimization_expert",
            "expert_version": "1.0.0",
            "task_candidate_digest": self.candidate["candidate_digest"],
            "claims": [{"claim_id": "large", "value": "x" * 17000,
                        "evidence_refs": ["dataset:A"]}],
        }
        report = reconcile_expert_results(plan, [result])
        self.assertEqual(report["status"], "incomplete")
        self.assertTrue(any("value exceeds size limit" in item["reason"]
                            for item in report["invalid_results"]))


if __name__ == "__main__":
    unittest.main()
