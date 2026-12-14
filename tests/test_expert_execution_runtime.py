import hashlib
import json
import unittest
import time
import tempfile
import sqlite3
from pathlib import Path

from adgi.cognition import CognitiveStateStore
from adgi.expert_evidence_runtime import CognitiveEvidenceResolver
from adgi.expert_routing import propose_expert_routes
from adgi.expert_orchestration import prepare_expert_orchestration, reconcile_expert_results
from adgi.expert_worker_runtime import (
    DeterministicFakeExpertProvider, ExpertInvocationResponse,
)
from adgi.expert_execution_runtime import (
    ExpertExecutionError, InMemoryAttemptLedger, SQLiteAttemptLedger,
    adapt_worker_result_to_reconciliation, create_plan_bound_request,
    execute_expert_plan, validate_orchestration_plan,
)


def make_candidate():
    item = {
        "schema": "adgi-task-model-candidate-v1",
        "candidate_id": "execution-test",
        "provenance": {
            "conversation_id": "execution-conversation",
            "turn_id": "turn-1",
            "interpretation_id": "interpretation-1",
            "source_text_digest": hashlib.sha256("please optimize the schedule plan".encode()).hexdigest(),
        },
        "source_text": "please optimize the schedule plan",
        "intent": {"operation_hint": "analyze", "user_goal": "analyze"},
        "entities": [], "candidate_arguments": {}, "constraints": [],
        "temporal_context": [], "coreferences": [], "unresolved_slots": [],
        "review_status": "awaiting_user_confirmation",
        "executable": False, "capability_id": None,
        "dispatch_authority": "none", "user_confirmed": False,
        "world_state_mutated": False,
    }
    encoded = json.dumps(item, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    item["candidate_digest"] = hashlib.sha256(encoded).hexdigest()
    return item


def make_plan():
    candidate = make_candidate()
    route = propose_expert_routes(candidate)
    expert = route["selected_expert_id"]
    version = next(x["expert_version"] for x in route["proposals"]
                   if x["expert_id"] == expert)
    items = [
        {"work_item_id": "first", "expert_id": expert, "expert_version": version,
         "objective": "Produce the first analysis", "depends_on": [],
         "required_evidence": ["source-record"], "expected_outputs": ["summary"]},
        {"work_item_id": "second", "expert_id": expert, "expert_version": version,
         "objective": "Review the first analysis", "depends_on": ["first"],
         "required_evidence": ["source-record"], "expected_outputs": ["review"]},
    ]
    return prepare_expert_orchestration(candidate, route, items), expert, version


class ExpertExecutionRuntimeTests(unittest.TestCase):
    def test_plan_validator_rejects_recomputed_digest_with_missing_contract_fields(self):
        plan, _, _ = make_plan()
        forged = json.loads(json.dumps(plan))
        del forged["work_items"][0]["expected_outputs"]
        unsigned = {k: v for k, v in forged.items() if k != "plan_digest"}
        forged["plan_digest"] = hashlib.sha256(json.dumps(
            unsigned, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        with self.assertRaisesRegex(ExpertExecutionError, "expected_outputs"):
            validate_orchestration_plan(forged)

    def test_request_is_derived_from_plan_and_binds_provenance(self):
        plan, expert, version = make_plan()
        request = create_plan_bound_request(
            plan, "first", run_id="run-1", task_id="task-1",
            attempt_id="attempt-1", context={"question": "analyze"},
        )
        self.assertEqual(request.expert_id, expert)
        self.assertEqual(request.expert_version, version)
        provenance = request.context["_adgi_execution_provenance"]
        self.assertEqual(provenance["plan_digest"], plan["plan_digest"])
        self.assertEqual(provenance["task_candidate_digest"], plan["task_candidate_digest"])
        self.assertEqual(provenance["expected_outputs"], ("summary",))
        with self.assertRaisesRegex(ExpertExecutionError, "reserved"):
            create_plan_bound_request(
                plan, "first", run_id="r", task_id="t", attempt_id="a",
                context={"_adgi_execution_provenance": {}},
            )

    def test_adapter_rejects_cross_plan_attempt_and_non_success_results(self):
        plan, expert, version = make_plan()
        request = create_plan_bound_request(
            plan, "first", run_id="r", task_id="t", attempt_id="a",
        )
        base = {
            "schema": "adgi-expert-worker-result-v1",
            "run_id": "r", "task_id": "t", "work_item_id": "first",
            "attempt_id": "a", "expert_id": expert, "expert_version": version,
            "request_digest": request.request_digest, "status": "succeeded",
            "output": {"summary": "ok", "claims": []},
            "executable": False, "dispatch_authority": "none",
            "world_state_mutated": False,
            "plan_digest": plan["plan_digest"],
            "task_candidate_digest": plan["task_candidate_digest"],
        }
        forged = dict(base, plan_digest="0" * 64)
        with self.assertRaisesRegex(ExpertExecutionError, "provenance"):
            adapt_worker_result_to_reconciliation(plan, request, forged)
        forged = dict(base, attempt_id="another-attempt")
        with self.assertRaisesRegex(ExpertExecutionError, "provenance"):
            adapt_worker_result_to_reconciliation(plan, request, forged)
        forged = dict(base, status="provider_failed")
        with self.assertRaisesRegex(ExpertExecutionError, "non-success"):
            adapt_worker_result_to_reconciliation(plan, request, forged)

    def test_adapter_requires_exact_claim_schema_and_expected_outputs(self):
        plan, expert, version = make_plan()
        request = create_plan_bound_request(
            plan, "first", run_id="r", task_id="t", attempt_id="a",
        )
        base = {
            "schema": "adgi-expert-worker-result-v1",
            "run_id": "r", "task_id": "t", "work_item_id": "first",
            "attempt_id": "a", "expert_id": expert, "expert_version": version,
            "request_digest": request.request_digest, "status": "succeeded",
            "output": {"summary": "ok", "claims": [{"claim_id": "x", "value": 1,
                                                       "evidence_refs": [], "trusted": True}]},
            "executable": False, "dispatch_authority": "none",
            "world_state_mutated": False,
            "plan_digest": plan["plan_digest"],
            "task_candidate_digest": plan["task_candidate_digest"],
        }
        with self.assertRaisesRegex(ExpertExecutionError, "exactly"):
            adapt_worker_result_to_reconciliation(plan, request, base)
        base["output"] = {"claims": []}
        with self.assertRaisesRegex(ExpertExecutionError, "missing expected"):
            adapt_worker_result_to_reconciliation(plan, request, base)

    def test_executor_runs_waves_and_hands_off_only_structured_candidate_artifacts(self):
        plan, expert, _ = make_plan()
        fixtures = {
            "first": {"summary": "first result", "claims": [
                {"claim_id": "first-summary", "value": "first result",
                 "evidence_refs": ["source:1"]}]},
            "second": {"review": "reviewed", "claims": [
                {"claim_id": "review-result", "value": "reviewed",
                 "evidence_refs": ["source:2"]}]},
        }

        class CapturingProvider:
            def __init__(self):
                self.requests = []

            def invoke_expert(self, request):
                self.requests.append(request)
                return ExpertInvocationResponse(
                    status="succeeded", output=fixtures[request.work_item_id],
                )

        provider = CapturingProvider()
        ledger = InMemoryAttemptLedger()
        report = execute_expert_plan(
            plan, {expert: provider}, run_id="run-1", task_id="task-1",
            max_workers=2, timeout_seconds=5, ledger=ledger,
        )
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["reconciliation"]["status"], "complete")
        self.assertFalse(report["executable"])
        self.assertEqual(report["dispatch_authority"], "none")
        self.assertEqual(len(report["attempts"]), 2)
        self.assertEqual(len(ledger.snapshot()), 2)
        second_request = next(req for req in provider.requests if req.work_item_id == "second")
        dependency = second_request.dependency_artifacts["first"]
        self.assertEqual(dependency["source_status"], "candidate_only_unresolved_evidence")
        self.assertEqual(dependency["claims"][0]["claim_id"], "first-summary")
        self.assertTrue(report["evidence_refs_are_unresolved"])
        self.assertFalse(report["durable_ledger"])
        second_request = next(
            result for result in report["worker_results"].values()
            if result["work_item_id"] == "second"
        )
        self.assertEqual(second_request["status"], "succeeded")


    def test_provider_failure_is_preserved_and_blocks_downstream_work(self):
        plan, expert, _ = make_plan()

        class FailingFirstProvider:
            def __init__(self):
                self.calls = []

            def invoke_expert(self, request):
                self.calls.append(request.work_item_id)
                if request.work_item_id == "first":
                    return ExpertInvocationResponse(
                        status="provider_failed", output={},
                        limitations=("fixture failure",),
                    )
                return ExpertInvocationResponse(
                    status="succeeded",
                    output={"review": "should not run", "claims": []},
                )

        provider = FailingFirstProvider()
        ledger = InMemoryAttemptLedger()
        report = execute_expert_plan(
            plan, {expert: provider}, run_id="run-failure", task_id="task-failure",
            timeout_seconds=2, ledger=ledger,
        )
        self.assertEqual(provider.calls, ["first"])
        self.assertEqual(report["attempts"][0]["status"], "provider_failed")
        self.assertIn("second", report["blocked_work_items"])
        self.assertEqual([event.status for event in ledger.snapshot()], ["provider_failed"])
        self.assertEqual(report["reconciliation"]["status"], "incomplete")

    def test_timeout_is_recorded_and_late_dependency_is_not_admitted(self):
        plan, expert, _ = make_plan()

        class SlowProvider:
            def __init__(self):
                self.calls = []

            def invoke_expert(self, request):
                self.calls.append(request.work_item_id)
                time.sleep(0.08)
                output_key = "summary" if request.work_item_id == "first" else "review"
                return ExpertInvocationResponse(
                    status="succeeded",
                    output={output_key: "late", "claims": []},
                )

        provider = SlowProvider()
        ledger = InMemoryAttemptLedger()
        report = execute_expert_plan(
            plan, {expert: provider}, run_id="run-timeout", task_id="task-timeout",
            timeout_seconds=0.01, ledger=ledger,
        )
        self.assertEqual(report["attempts"][0]["status"], "timed_out")
        self.assertEqual(provider.calls, ["first"])
        self.assertIn("second", report["blocked_work_items"])
        self.assertEqual([event.status for event in ledger.snapshot()], ["timed_out"])
        self.assertEqual(report["reconciliation"]["status"], "incomplete")

    def test_idempotency_key_is_stable_and_duplicate_submission_is_rejected(self):
        plan, expert, _ = make_plan()
        fixtures = {
            "first": {"summary": "ok", "claims": []},
            "second": {"review": "ok", "claims": []},
        }
        ledger = InMemoryAttemptLedger()
        first_provider = DeterministicFakeExpertProvider(fixtures)
        first = execute_expert_plan(
            plan, {expert: first_provider}, run_id="stable-run",
            task_id="stable-task", timeout_seconds=2, ledger=ledger,
        )
        replay_provider = DeterministicFakeExpertProvider(fixtures)
        second = execute_expert_plan(
            plan, {expert: replay_provider}, run_id="stable-run",
            task_id="stable-task", timeout_seconds=2, ledger=ledger,
        )
        first_keys = [event["idempotency_key"] for event in first["attempt_ledger"]]
        duplicate = next(
            event for event in second["attempt_ledger"]
            if event["status"] == "duplicate_submission_rejected"
        )
        self.assertIn(duplicate["idempotency_key"], first_keys)
        self.assertEqual(len(set(first_keys)), 2)
        self.assertEqual(replay_provider.calls, [])
        self.assertIn("second", second["blocked_work_items"])
        self.assertEqual(len(ledger.snapshot()), 3)

    def test_changed_request_under_same_logical_key_is_rejected_as_conflict(self):
        plan, expert, _ = make_plan()
        fixtures = {
            "first": {"summary": "ok", "claims": []},
            "second": {"review": "ok", "claims": []},
        }
        ledger = InMemoryAttemptLedger()
        execute_expert_plan(
            plan, {expert: DeterministicFakeExpertProvider(fixtures)},
            run_id="conflict-run", task_id="conflict-task",
            context={"tenant": "original"}, timeout_seconds=2, ledger=ledger,
        )
        replay_provider = DeterministicFakeExpertProvider(fixtures)
        conflict = execute_expert_plan(
            plan, {expert: replay_provider},
            run_id="conflict-run", task_id="conflict-task",
            context={"tenant": "changed"}, timeout_seconds=2, ledger=ledger,
        )
        self.assertEqual(
            conflict["attempts"][0]["status"], "idempotency_conflict",
        )
        self.assertEqual(replay_provider.calls, [])

    def test_sqlite_attempt_ledger_persists_and_enforces_append_only_idempotency(self):
        plan, expert, _ = make_plan()
        fixtures = {
            "first": {"summary": "ok", "claims": []},
            "second": {"review": "ok", "claims": []},
        }
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "attempts.sqlite3"
            first_ledger = SQLiteAttemptLedger(database)
            first_provider = DeterministicFakeExpertProvider(fixtures)
            first = execute_expert_plan(
                plan, {expert: first_provider}, run_id="sqlite-run",
                task_id="sqlite-task", timeout_seconds=2, ledger=first_ledger,
            )
            self.assertTrue(first["durable_ledger"])
            self.assertEqual(first["ledger_type"], "sqlite")
            second_ledger = SQLiteAttemptLedger(database)
            replay_provider = DeterministicFakeExpertProvider(fixtures)
            second = execute_expert_plan(
                plan, {expert: replay_provider}, run_id="sqlite-run",
                task_id="sqlite-task", timeout_seconds=2, ledger=second_ledger,
            )
            self.assertEqual(replay_provider.calls, [])
            self.assertEqual(
                second["attempts"][0]["status"], "duplicate_submission_rejected",
            )
            self.assertEqual(len(second_ledger.snapshot()), 3)
            self.assertEqual(len(second["idempotency_reservations"]), 2)
            self.assertGreater(second_ledger.snapshot()[0].started_at, 1_600_000_000)
            with sqlite3.connect(database) as connection:
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "UPDATE attempt_events SET status='tampered' WHERE status='succeeded'"
                    )
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute("DELETE FROM attempt_events")
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute("DELETE FROM idempotency_registry")
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "UPDATE idempotency_registry SET logical_request_digest='tampered'"
                    )


    def test_evidence_resolver_gates_reconciliation_claim_support(self):
        plan, expert, version = make_plan()
        request = create_plan_bound_request(
            plan, "first", run_id="evidence-run", task_id="evidence-task",
            attempt_id="evidence-attempt",
        )
        with tempfile.TemporaryDirectory() as directory:
            store = CognitiveStateStore(Path(directory) / "cognition.json")
            store.add_evidence(
                "official-record", "official source material",
                "source:official", "independence:official",
            )
            resolver = CognitiveEvidenceResolver(store)
            base = {
                "schema": "adgi-expert-worker-result-v1",
                "run_id": request.run_id, "task_id": request.task_id,
                "work_item_id": request.work_item_id,
                "attempt_id": request.attempt_id, "expert_id": expert,
                "expert_version": version, "request_digest": request.request_digest,
                "status": "succeeded",
                "output": {
                    "summary": "grounded candidate",
                    "claims": [{
                        "claim_id": "grounded-claim", "value": "candidate value",
                        "evidence_refs": ["cognitive:evidence:official-record@1"],
                    }],
                },
                "executable": False, "dispatch_authority": "none",
                "world_state_mutated": False,
                "plan_digest": plan["plan_digest"],
                "task_candidate_digest": plan["task_candidate_digest"],
            }
            resolved = adapt_worker_result_to_reconciliation(
                plan, request, base, evidence_resolver=resolver,
            )
            self.assertEqual(
                resolved["evidence_resolution"]["grounded-claim"][0]["status"],
                "resolved",
            )
            self.assertEqual(
                resolved["claims"][0]["evidence_refs"],
                ["cognitive:evidence:official-record@1"],
            )

            missing = dict(base)
            missing["output"] = {
                "summary": "unsupported candidate",
                "claims": [{
                    "claim_id": "missing-source-claim", "value": "candidate value",
                    "evidence_refs": ["cognitive:evidence:missing@1"],
                }],
            }
            unresolved = adapt_worker_result_to_reconciliation(
                plan, request, missing, evidence_resolver=resolver,
            )
            self.assertEqual(
                unresolved["evidence_resolution"]["missing-source-claim"][0]["status"],
                "not_found",
            )
            self.assertEqual(unresolved["claims"][0]["evidence_refs"], [])
            second_request = create_plan_bound_request(
                plan, "second", run_id="evidence-run", task_id="evidence-task",
                attempt_id="second-attempt",
            )
            second_row = {
                "work_item_id": "second", "expert_id": second_request.expert_id,
                "expert_version": second_request.expert_version,
                "task_candidate_digest": plan["task_candidate_digest"],
                "claims": [],
            }
            reconciliation = reconcile_expert_results(plan, [unresolved, second_row])
            self.assertEqual(
                reconciliation["status"], "complete_with_unsupported_claims",
            )
            self.assertEqual(
                reconciliation["unsupported_claims"][0]["claim_id"],
                "missing-source-claim",
            )

    def test_executor_reports_ledger_resolution_without_claiming_truth_validation(self):
        plan, expert, _ = make_plan()
        with tempfile.TemporaryDirectory() as directory:
            store = CognitiveStateStore(Path(directory) / "cognition.json")
            store.add_evidence(
                "first-source", "first source content", "source:first",
                "independence:first",
            )
            store.add_evidence(
                "second-source", "second source content", "source:second",
                "independence:second",
            )
            provider = DeterministicFakeExpertProvider({
                "first": {"summary": "first result", "claims": [{
                    "claim_id": "first-claim", "value": "first result",
                    "evidence_refs": ["cognitive:evidence:first-source@1"],
                }]},
                "second": {"review": "reviewed", "claims": [{
                    "claim_id": "second-claim", "value": "reviewed",
                    "evidence_refs": ["cognitive:evidence:second-source@1"],
                }]},
            })
            report = execute_expert_plan(
                plan, {expert: provider}, run_id="evidence-run",
                task_id="evidence-task", timeout_seconds=2,
                evidence_resolver=CognitiveEvidenceResolver(store),
            )
            self.assertEqual(report["reconciliation"]["status"], "complete")
            self.assertFalse(report["evidence_refs_are_unresolved"])
            self.assertFalse(report["evidence_facts_verified"])
            self.assertEqual(
                report["evidence_resolution_mode"],
                "cognitive_ledger_record_integrity_only",
            )
            self.assertEqual(
                report["evidence_resolutions"]["first"]["first-claim"][0]["status"],
                "resolved",
            )



if __name__ == "__main__":
    unittest.main()
