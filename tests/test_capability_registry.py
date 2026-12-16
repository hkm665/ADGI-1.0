import json
import tempfile
import unittest
from pathlib import Path

from adgi import audit_architecture, describe_capabilities
from adgi.runtime import _HANDLERS, run_workflow
from adgi.capability_registry import CAPABILITIES
from adgi.induced_language_grounding import train_induced_language_model
from adgi.induced_action_models import train_action_models
from adgi.foundation_skill_ledger import (_empty_ledger, add_candidate, record_validation,
                                           promote_skill, save_ledger)

ROOT = Path(__file__).resolve().parents[1]


class CapabilityRegistryTests(unittest.TestCase):
    def test_registered_capabilities_are_runtime_reachable(self):
        catalog = describe_capabilities()
        self.assertGreaterEqual(len(catalog), 25)
        self.assertIn("language_understand", _HANDLERS)
        for item in catalog:
            self.assertIn(item['task_type'], _HANDLERS)
            self.assertTrue(item['module'])
            self.assertTrue(item['input_contract'])

    def test_foundation_corpus_validation_is_registered_and_runtime_callable(self):
        record = {
            "id": "runtime-foundation-1", "domain": "python", "topic": "resource-lifecycle",
            "task_type": "debugging", "difficulty": "L2",
            "scenario": "A file handle leaks when an exception is raised.",
            "prompt": "Explain a safe resource-lifecycle fix.",
            "reference_answer": "Use a context manager.",
            "verification": {"status": "passed", "method": "unit_test", "evidence": "test-close",
                            "negative_case": {"input": {"path": "missing"}, "expected_failure_kind": "FileNotFoundError",
                                              "status": "passed", "evidence": "test-negative-close"}},
            "provenance": {"source_id": "ORIGINAL-1", "source_url": "https://example.invalid",
                           "source_version": "1", "content_hash": "a" * 64},
            "license": {"status": "approved_reuse", "reuse_allowed": True, "spdx": "CC0-1.0",
                        "evidence_url": "https://example.invalid/license"},
            "review": {"status": "approved", "reviewer_class": "domain_expert"},
            "split": "train", "split_family": "runtime-family-1",
        }
        self.assertIn("foundation_corpus_validate", _HANDLERS)
        workflow = {"schema_version": 1, "name": "foundation-corpus-smoke", "tasks": [
            {"id": "validate", "type": "foundation_corpus_validate", "input": {"records": [record]}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json",
                                  run_id="foundation-corpus-smoke")
        self.assertEqual(report["summary"]["failed"], 0)
        output = report["tasks"][0]["output"]
        self.assertEqual(output["training_eligible_count"], 1)
        self.assertEqual(output["quarantined_count"], 0)

    def test_foundation_lesson_to_candidate_pipeline_runs_through_runtime(self):
        curriculum = json.loads((ROOT / "knowledge/foundation/technical_foundations_expanded_v2.json").read_text(encoding="utf-8"))
        workflow = {"schema_version": 1, "name": "foundation-task-generation-smoke", "tasks": [
            {"id": "generate", "type": "foundation_tasks_generate", "input": {
                "curriculum": curriculum,
                "source_url": "https://github.com/hkm665/ADGI-1.0/blob/main/knowledge/foundation/technical_foundations_expanded_v2.json",
                "source_version": curriculum["version"],
            }}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json",
                                  run_id="foundation-task-generation-smoke")
        self.assertEqual(report["summary"]["failed"], 0, msg=json.dumps(report["tasks"], ensure_ascii=False))
        output = report["tasks"][0]["output"]
        self.assertGreater(output["candidate_count"], 0)
        self.assertTrue(all(x["review"]["status"] == "pending" for x in output["candidates"]))
        validation = CAPABILITIES["foundation_corpus_validate"][0]({"records": output["candidates"]})
        self.assertEqual(validation["training_eligible_count"], 0)
        self.assertEqual(validation["quarantined_count"], output["candidate_count"])

    def test_engineering_scenario_corpus_is_adapted_through_runtime(self):
        dataset = json.loads((ROOT / "knowledge/foundation/scenario_corpus/batch01_engineering_scenarios.json").read_text(encoding="utf-8"))
        workflow = {"schema_version": 1, "name": "foundation-scenario-adapter-smoke", "tasks": [
            {"id": "adapt", "type": "foundation_scenarios_generate", "input": {
                "dataset": dataset,
                "source_url": "https://github.com/hkm665/ADGI-1.0/blob/8f710734c82a525d8a378221f747b26517a1f046/knowledge/foundation/scenario_corpus/batch01_engineering_scenarios.json",
                "source_version": dataset["version"],
            }}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json",
                                  run_id="foundation-scenario-adapter-smoke")
        self.assertEqual(report["summary"]["failed"], 0, msg=json.dumps(report["tasks"], ensure_ascii=False))
        output = report["tasks"][0]["output"]
        self.assertEqual(output["candidate_count"], dataset["record_count"])
        self.assertEqual(sum(output["split_counts"].values()), dataset["record_count"])
        self.assertTrue(all(row["review"]["status"] == "pending" for row in output["candidates"]))
        self.assertTrue(all(row["verification"]["status"] == "not_run" for row in output["candidates"]))
        validation = CAPABILITIES["foundation_corpus_validate"][0]({"records": output["candidates"]})
        self.assertEqual(validation["training_eligible_count"], 0)
        self.assertEqual(validation["quarantined_count"], dataset["record_count"])


    def test_foundation_skill_runtime_can_require_external_custody_anchor(self):
        import os
        from unittest.mock import patch
        from adgi.foundation_skill_ledger import create_ledger_anchor
        from adgi.capability_registry import CAPABILITIES
        skill = {
            "skill_id": "anchored-employee", "task_family": "employee_payload",
            "description": "Validate anchored employee payload.",
            "input_schema": {"type": "object", "required": ["employee_id"]},
            "output_schema": {"type": "object", "required": ["valid"]},
            "operators": [{"name": "require_fields", "config": {"fields": ["employee_id"]}}],
            "preconditions": ["Decoded JSON input."], "failure_boundaries": ["No authorization check."],
            "provenance": {"dataset_id": "anchor-test", "dataset_version": "1",
                "source_partition": "synthesis_input",
                "source_example_ids": ["source-employee-001"],
                "source_example_hashes": ["c" * 64],
                "generator_id": "generator", "code_version": "git:test",
                "dependency_version": "stdlib", "validator_version": "v1"},
        }
        ledger = _empty_ledger()
        candidate = add_candidate(ledger, skill)
        record_validation(ledger, "anchored-employee", candidate["version"],
            license_status="approved_reuse", content_review_status="expert_approved",
            verification_status="passed", oracle_id="oracle", evidence_ref="sha256:verify",
            oracle_kind="json_schema", generator_id="generator", negative_case_passed=True,
            negative_case_evidence_ref="sha256:negative", reviewer_id="reviewer",
            reviewer_domain="hr", review_evidence_ref="sha256:review",
            validation_run_id="anchor-validation-001",
            validation_report_sha256="d" * 64, validation_dataset_sha256="e" * 64,
            validation_split="validation", validation_record_count=3, validation_pass_count=3)
        promote_skill(ledger, "anchored-employee", candidate["version"],
                      approver="approver", approval_ref="approval")
        key = "test-custodian-key-material-with-at-least-32-bytes"
        anchor = create_ledger_anchor(ledger, anchor_id="a1", custodian_id="custodian", key=key)
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.json"
            anchor_path = Path(temp) / "anchor.json"
            save_ledger(ledger_path, ledger)
            anchor_path.write_text(json.dumps(anchor), encoding="utf-8")
            params = {"ledger_path": str(ledger_path), "skill_id": "anchored-employee",
                      "payload": {"employee_id": "E-1"}, "anchor_path": str(anchor_path),
                      "anchor_key_env": "ADGI_TEST_LEDGER_ANCHOR_KEY"}
            with patch.dict(os.environ, {"ADGI_TEST_LEDGER_ANCHOR_KEY": key}):
                output = CAPABILITIES["foundation_skill_execute_active"][0](params)
        self.assertTrue(output["external_anchor_verified"])
        self.assertEqual(output["status"], "succeeded")

    def test_promoted_foundation_skill_executes_through_unified_runtime(self):
        skill = {
            "skill_id": "employee-payload",
            "task_family": "employee_payload_validation",
            "description": "Validate a minimal employee payload.",
            "input_schema": {"type": "object", "required": ["employee_id", "status"],
                             "properties": {"employee_id": {"type": "string"},
                                            "status": {"type": "string", "enum": ["active", "inactive"]}},
                             "additionalProperties": False},
            "output_schema": {"type": "object", "required": ["valid"]},
            "operators": [{"name": "require_fields", "config": {"fields": ["employee_id", "status"]}},
                          {"name": "enum_check", "config": {"field": "status", "values": ["active", "inactive"]}}],
            "preconditions": ["Payload is decoded JSON."],
            "failure_boundaries": ["Does not verify identity or employment authority."],
            "provenance": {"dataset_id": "foundation-runtime-test", "dataset_version": "1",
                           "source_partition": "synthesis_input",
                           "source_example_ids": ["source-employee-001"],
                           "source_example_hashes": ["b" * 64],
                           "generator_id": "test-authoring-service",
                           "code_version": "git:test", "dependency_version": "stdlib",
                           "validator_version": "validator-v1"},
        }
        ledger = _empty_ledger()
        candidate = add_candidate(ledger, skill)
        record_validation(ledger, "employee-payload", candidate["version"],
                          license_status="approved_reuse", content_review_status="expert_approved",
                          verification_status="passed", oracle_id="json-schema-oracle-v1",
                          evidence_ref="sha256:independent-test-evidence",
                          oracle_kind="json_schema", generator_id="test-authoring-service",
                          negative_case_passed=True,
                          negative_case_evidence_ref="sha256:negative-case-evidence",
                          reviewer_id="independent-reviewer-01", reviewer_domain="hr-systems",
                          review_evidence_ref="sha256:expert-review-evidence",
                          validation_run_id="runtime-validation-001",
                          validation_report_sha256="d" * 64,
                          validation_dataset_sha256="e" * 64,
                          validation_split="validation", validation_record_count=5,
                          validation_pass_count=5)
        promote_skill(ledger, "employee-payload", candidate["version"],
                      approver="release-manager", approval_ref="approval-001")
        workflow = {"schema_version": 1, "name": "foundation-skill-runtime", "tasks": [
            {"id": "execute", "type": "foundation_skill_execute_active", "input": {
                "ledger_path": "", "skill_id": "employee-payload",
                "payload": {"employee_id": "E-100", "status": "active"}}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "foundation-ledger.json"
            save_ledger(ledger_path, ledger)
            workflow["tasks"][0]["input"]["ledger_path"] = str(ledger_path)
            report = run_workflow(workflow, state_path=Path(temp) / "runtime-state.json",
                                  run_id="foundation-skill-runtime")
        self.assertEqual(report["summary"]["failed"], 0, msg=json.dumps(report["tasks"], ensure_ascii=False))
        output = report["tasks"][0]["output"]
        self.assertEqual(output["status"], "succeeded")
        self.assertTrue(output["output"]["valid"])
        self.assertFalse(output["state_mutated"])

    def test_semantic_grounding_suite_runs_through_one_runtime(self):
        workflow = json.loads((ROOT / 'examples/workflows/alpha53_semantic_grounding_suite.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / 'state.json', run_id='alpha53-semantic-suite')
        self.assertEqual(report['summary']['task_count'], 9)
        self.assertEqual(report['summary']['failed'], 0, msg=json.dumps(report['tasks'], ensure_ascii=False))
        self.assertEqual(report['summary']['succeeded'], 9)
        self.assertEqual(report['cognitive_state']['claim_status_counts']['conditional'], 9)

    def test_world_state_runtime_capability_uses_raw_language_semantics(self):
        language_data = json.loads((ROOT / "examples/language_grounding_zh/annotated_seed.json").read_text(encoding="utf-8"))
        action_data = json.loads((ROOT / "examples/action_induction_zh/buy_action_observations.json").read_text(encoding="utf-8"))
        language_model = train_induced_language_model(language_data)
        for i, (actor, obj) in enumerate([("小明", "电脑"), ("小华", "手机"), ("小李", "相机"), ("小王", "茶"), ("小陈", "书")]):
            facts = [{"predicate": "available", "subject": obj}]
            action_data["training"].append({"id": f"registry-blocked-{i}", "utterance": f"{actor}买了{obj}",
                                            "outcome": "blocked", "before": {"facts": facts}, "after": {"facts": facts}})
        action_model = train_action_models(action_data, language_model)
        state = {"facts": [{"predicate": "has_funds", "subject": "小吴"},
                           {"predicate": "available", "subject": "报纸"}]}
        handler = CAPABILITIES["chinese_sentence_to_world_state"][0]
        result = handler({"text": "小吴买了报纸。", "language_model": language_model,
                          "action_model": action_model, "state": state})
        self.assertEqual(result["status"], "conditional_predictions")
        self.assertEqual(result["event_predictions"][0]["status"], "conditional_prediction")
        self.assertEqual(result["state_before"], state)
        self.assertEqual(result["state_after"], state)
        self.assertFalse(result["state_mutated"])

    def test_expert_worker_contract_is_part_of_public_package_surface(self):
        from adgi import (ExpertDescriptor, ExpertInvocationRequest,
                          ExpertInvocationResponse, ExpertWorkerContractError,
                          DeterministicFakeExpertProvider, invoke_expert_candidate)
        self.assertTrue(callable(ExpertDescriptor))
        self.assertTrue(callable(ExpertInvocationRequest.create))
        self.assertTrue(callable(ExpertInvocationResponse))
        self.assertTrue(callable(ExpertWorkerContractError))
        self.assertTrue(callable(DeterministicFakeExpertProvider))
        self.assertTrue(callable(invoke_expert_candidate))

    def test_architecture_audit_reports_import_graph_and_islands(self):
        report = audit_architecture(ROOT)
        self.assertGreaterEqual(report['module_count'], 50)
        self.assertIn('adgi.runtime', report['runtime_reachable_modules'])
        self.assertIn('adgi', report['runtime_reachable_modules'])
        self.assertIn('adgi.capability_registry', report['runtime_reachable_modules'])
        self.assertEqual(report['module_count'], report['runtime_reachable_count'] + report['unreachable_count'])
        self.assertIn('limitations', report)
        self.assertIn('adgi.native_semantic_evaluation', report['low_level_library_modules'])
        self.assertIn('adgi.native_semantic_evaluation', report['unreachable_but_test_referenced'])
        self.assertIn('adgi.long_context_benchmark', report['standalone_research_modules'])
        self.assertIn('adgi.long_context_causal', report['standalone_research_modules'])
        self.assertIn('adgi.checkpoint_roundtrip_worker', report['standalone_research_modules'])
        self.assertEqual(report['unreachable_non_entrypoint_count'], 0)

    def test_cli_audit_and_capabilities(self):
        import subprocess, sys
        audit = subprocess.run([sys.executable, '-m', 'adgi', 'audit', '--project-root', str(ROOT),
                                '--output', str(ROOT / 'artifacts' / 'test_architecture_audit.json')],
                               cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(audit.returncode, 0, msg=audit.stdout + audit.stderr)
        caps = subprocess.run([sys.executable, '-m', 'adgi', 'capabilities'], cwd=ROOT,
                              text=True, capture_output=True)
        self.assertEqual(caps.returncode, 0, msg=caps.stdout + caps.stderr)
        parsed = json.loads(caps.stdout)
        self.assertGreaterEqual(len(parsed['runtime_task_types']), 25)


if __name__ == '__main__':
    unittest.main()
